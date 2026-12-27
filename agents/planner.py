import math
import re
from dataclasses import dataclass, field
from enum import Enum


class PlanValidationError(ValueError):
    """Raised when a structured plan fails validation before execution."""


class StepKind(str, Enum):
    TOOL = "tool"
    MODEL = "model"


class StepStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    TIMED_OUT = "timed_out"
    # Never ran because an earlier step failed/timed out/exceeded the
    # budget and the run aborted (see agents/executor.py).
    SKIPPED = "skipped"


CONDITION_OPERATORS = (
    "equals",
    "not_equals",
    "contains",
    "not_contains",
    "gt",
    "gte",
    "lt",
    "lte",
    "is_empty",
    "is_not_empty",
)
_NUMERIC_OPERATORS = ("gt", "gte", "lt", "lte")
_VALUELESS_OPERATORS = ("is_empty", "is_not_empty")


@dataclass
class StepCondition:
    """Gate a step on an earlier step's result (conditional branch).

    ``step_id`` must also be declared in the step's ``depends_on``,
    so the gated-on step is guaranteed to have succeeded before the
    condition is evaluated. The comparison is a fixed operator set
    over the result text -- never an evaluated expression. Numeric
    operators parse both sides as floats; a non-numeric or
    non-finite (``nan``/``inf``) result makes the condition not
    match (the branch is simply not taken), and a non-finite
    ``value`` is rejected by :func:`validate_plan` -- otherwise a
    ``nan`` threshold would silently disable the branch for every
    result and an ``inf`` threshold would degenerate to always /
    never matching.
    """

    step_id: str
    operator: str
    value: str | None = None

    def to_dict(self) -> dict:
        return {
            "step_id": self.step_id,
            "operator": self.operator,
            "value": self.value,
        }


def evaluate_condition(condition: StepCondition, result: str) -> bool:
    """Whether ``result`` satisfies ``condition`` (see StepCondition)."""
    operator, value = condition.operator, condition.value
    if operator == "is_empty":
        return not result.strip()
    if operator == "is_not_empty":
        return bool(result.strip())
    if operator == "equals":
        return result == value
    if operator == "not_equals":
        return result != value
    if operator == "contains":
        return value in result
    if operator == "not_contains":
        return value not in result
    if operator in _NUMERIC_OPERATORS:
        try:
            left, right = float(result), float(value)
        except (TypeError, ValueError):
            return False
        if not (math.isfinite(left) and math.isfinite(right)):
            return False
        return {
            "gt": left > right,
            "gte": left >= right,
            "lt": left < right,
            "lte": left <= right,
        }[operator]
    raise PlanValidationError(f"条件运算符不合法: {operator!r}")


@dataclass
class PlanStep:
    """One executable step of a structured plan.

    ``depends_on`` lists ids of earlier steps that must succeed before
    this step runs. A step receives an earlier step's output by
    referencing it in ``argument`` as ``{{step-id.result}}``; every
    referenced step must also be declared in ``depends_on`` or
    ``depends_on_any`` (enforced by :func:`validate_plan`), so data
    flow is always explicit.

    ``depends_on_any`` is the branch-join form: the step runs once
    every listed step is terminal and at least one succeeded; a
    reference to a listed step that was skipped (branch not taken)
    resolves to ``""``. ``condition`` gates the step on an earlier
    result; a non-matching condition marks the step ``skipped``
    (``skip_reason="condition_not_met"``) without aborting the run,
    and steps depending on a skipped step are likewise skipped
    (``"dependency_skipped"``) unless they join via
    ``depends_on_any``.

    Consecutive steps sharing a ``parallel_group`` run concurrently
    once reached; steps without a group keep the original sequential
    order, so existing plans are unchanged. Group members may not
    depend on (or be gated on) each other.

    ``resolved_argument``/``result``/``error``/``duration_ms`` are
    filled in by the executor; a freshly planned step is ``pending``
    with all of them unset.
    """

    step_id: str
    kind: StepKind
    argument: str
    explanation: str
    tool_name: str | None = None
    depends_on: list[str] = field(default_factory=list)
    depends_on_any: list[str] = field(default_factory=list)
    condition: StepCondition | None = None
    parallel_group: str | None = None
    status: StepStatus = StepStatus.PENDING
    skip_reason: str | None = None
    resolved_argument: str | None = None
    result: str | None = None
    error: str | None = None
    duration_ms: float | None = None

    def to_dict(self) -> dict:
        return {
            "step_id": self.step_id,
            "kind": self.kind.value,
            "tool": self.tool_name,
            "argument": self.argument,
            "resolved_argument": self.resolved_argument,
            "depends_on": list(self.depends_on),
            "depends_on_any": list(self.depends_on_any),
            "condition": self.condition.to_dict() if self.condition else None,
            "parallel_group": self.parallel_group,
            "explanation": self.explanation,
            "status": self.status.value,
            "skip_reason": self.skip_reason,
            "result": self.result,
            "error": self.error,
            "duration_ms": self.duration_ms,
        }


@dataclass
class Plan:
    """A structured, validated-before-execution agent plan."""

    task: str
    steps: list[PlanStep] = field(default_factory=list)

    # Backward-compatible views of the first step (the original
    # single-step response fields ``plan``/``tool`` keep this meaning
    # for multi-step plans; ``result`` is the last step's result).
    @property
    def tool_name(self) -> str | None:
        return self.steps[0].tool_name if self.steps else None

    @property
    def argument(self) -> str:
        return self.steps[0].argument if self.steps else ""

    @property
    def explanation(self) -> str:
        return self.steps[0].explanation if self.steps else ""

    def to_dict(self) -> dict:
        return {"task": self.task, "steps": [s.to_dict() for s in self.steps]}


# Hard ceiling regardless of configuration: a plan is a bounded tool
# chain, not an unbounded program. AGENT_MAX_STEPS may lower it.
MAX_STEPS = 20
MAX_ARGUMENT_LENGTH = 4000

# {{step-id.result}} -- the only supported result reference. Step ids
# are restricted to word characters and hyphens so references stay
# unambiguous inside free-text arguments.
_RESULT_REFERENCE = re.compile(r"\{\{\s*([A-Za-z0-9_-]+)\.result\s*\}\}")


def referenced_step_ids(argument: str) -> list[str]:
    """Step ids referenced by ``{{step-id.result}}``, in first-use order."""
    seen: list[str] = []
    for match in _RESULT_REFERENCE.finditer(argument):
        if match.group(1) not in seen:
            seen.append(match.group(1))
    return seen


def resolve_argument(argument: str, results: dict[str, str]) -> str:
    """Substitute ``{{step-id.result}}`` references with step results.

    Raises :class:`PlanValidationError` if a referenced result is
    missing (the executor aborts on the first failure, so this only
    happens for a hand-built plan executed out of order).
    """

    def replace(match: re.Match) -> str:
        step_id = match.group(1)
        if step_id not in results:
            raise PlanValidationError(f"步骤结果不可用: {step_id}")
        return results[step_id]

    return _RESULT_REFERENCE.sub(replace, argument)


def validate_plan(
    plan: Plan, allowed_tools: list[str], max_steps: int = MAX_STEPS
) -> None:
    """Reject malformed plans before any tool or model call runs.

    Dependencies must point at strictly earlier steps, which makes
    cycles, self-dependencies and forward references impossible by
    construction; every ``{{step-id.result}}`` reference must be
    backed by a declared dependency.
    """
    if isinstance(max_steps, bool) or not isinstance(max_steps, int):
        raise PlanValidationError("步数上限必须是整数")
    if not 1 <= max_steps <= MAX_STEPS:
        raise PlanValidationError(f"步数上限必须在 1 到 {MAX_STEPS} 之间")
    if not plan.task or not plan.task.strip():
        raise PlanValidationError("计划任务不能为空")
    if not plan.steps:
        raise PlanValidationError("计划至少需要一个步骤")
    if len(plan.steps) > max_steps:
        raise PlanValidationError(f"计划步骤数超过上限 {max_steps}")
    # Parallel groups must be consecutive: a group name reappearing
    # after other steps would make the execution order ambiguous.
    seen_groups: set[str] = set()
    previous_group: str | None = None
    for step in plan.steps:
        group = step.parallel_group
        if group is not None and group != previous_group:
            if group in seen_groups:
                raise PlanValidationError(
                    f"并行组 {group} 的步骤必须连续排列"
                )
            seen_groups.add(group)
        previous_group = group
    group_of = {s.step_id: s.parallel_group for s in plan.steps}
    earlier_ids: set[str] = set()
    for step in plan.steps:
        if not step.step_id or not step.step_id.strip():
            raise PlanValidationError("步骤 id 不能为空")
        if step.step_id in earlier_ids:
            raise PlanValidationError(f"步骤 id 重复: {step.step_id}")
        if not isinstance(step.kind, StepKind):
            raise PlanValidationError(f"步骤类型不合法: {step.kind!r}")
        if not step.argument or not step.argument.strip():
            raise PlanValidationError(f"步骤 {step.step_id} 参数不能为空")
        if len(step.argument) > MAX_ARGUMENT_LENGTH:
            raise PlanValidationError(f"步骤 {step.step_id} 参数过长")
        if step.kind is StepKind.TOOL:
            if step.tool_name not in allowed_tools:
                raise PlanValidationError(f"工具未获准使用: {step.tool_name}")
        elif step.tool_name is not None:
            raise PlanValidationError(f"模型步骤 {step.step_id} 不应指定工具")
        if not isinstance(step.depends_on, list) or not all(
            isinstance(dep, str) for dep in step.depends_on
        ):
            raise PlanValidationError(f"步骤 {step.step_id} 依赖必须是 id 列表")
        if len(set(step.depends_on)) != len(step.depends_on):
            raise PlanValidationError(f"步骤 {step.step_id} 依赖重复")
        for dep in step.depends_on:
            if dep == step.step_id:
                raise PlanValidationError(f"步骤 {step.step_id} 不能依赖自身")
            if dep not in earlier_ids:
                raise PlanValidationError(
                    f"步骤 {step.step_id} 依赖了不存在或尚未执行的步骤: {dep}"
                )
        if step.parallel_group is not None and (
            not isinstance(step.parallel_group, str)
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", step.parallel_group)
        ):
            raise PlanValidationError(
                f"步骤 {step.step_id} 并行组名不合法"
            )
        if not isinstance(step.depends_on_any, list) or not all(
            isinstance(dep, str) for dep in step.depends_on_any
        ):
            raise PlanValidationError(
                f"步骤 {step.step_id} depends_on_any 必须是 id 列表"
            )
        if len(set(step.depends_on_any)) != len(step.depends_on_any):
            raise PlanValidationError(
                f"步骤 {step.step_id} depends_on_any 重复"
            )
        for dep in step.depends_on_any:
            if dep == step.step_id:
                raise PlanValidationError(f"步骤 {step.step_id} 不能依赖自身")
            if dep not in earlier_ids:
                raise PlanValidationError(
                    f"步骤 {step.step_id} 依赖了不存在或尚未执行的步骤: {dep}"
                )
            if dep in step.depends_on:
                raise PlanValidationError(
                    f"步骤 {step.step_id} 的依赖 {dep} 不能同时出现在"
                    " depends_on 与 depends_on_any"
                )
        if step.parallel_group is not None:
            for dep in [*step.depends_on, *step.depends_on_any]:
                if group_of.get(dep) == step.parallel_group:
                    raise PlanValidationError(
                        f"步骤 {step.step_id} 不能依赖同一并行组的步骤: {dep}"
                    )
        if step.condition is not None:
            condition = step.condition
            if not isinstance(condition, StepCondition):
                raise PlanValidationError(
                    f"步骤 {step.step_id} 条件格式不合法"
                )
            if condition.operator not in CONDITION_OPERATORS:
                raise PlanValidationError(
                    f"步骤 {step.step_id} 条件运算符不合法: "
                    f"{condition.operator!r}"
                )
            if condition.step_id not in step.depends_on:
                raise PlanValidationError(
                    f"步骤 {step.step_id} 的条件步骤 {condition.step_id} "
                    "必须在 depends_on 中声明"
                )
            if condition.operator in _VALUELESS_OPERATORS:
                if condition.value is not None:
                    raise PlanValidationError(
                        f"步骤 {step.step_id} 条件 {condition.operator} "
                        "不应带 value"
                    )
            elif not isinstance(condition.value, str):
                raise PlanValidationError(
                    f"步骤 {step.step_id} 条件 {condition.operator} "
                    "必须带字符串 value"
                )
            elif len(condition.value) > MAX_ARGUMENT_LENGTH:
                raise PlanValidationError(
                    f"步骤 {step.step_id} 条件 value 过长"
                )
            elif condition.operator in _NUMERIC_OPERATORS:
                try:
                    numeric_value = float(condition.value)
                except ValueError:
                    raise PlanValidationError(
                        f"步骤 {step.step_id} 数值条件 value 不是数字: "
                        f"{condition.value!r}"
                    ) from None
                # float() also accepts "nan"/"inf" and overflows
                # "1e999" to inf; those thresholds would silently
                # make the branch never/always match.
                if not math.isfinite(numeric_value):
                    raise PlanValidationError(
                        f"步骤 {step.step_id} 数值条件 value 必须是有限数值: "
                        f"{condition.value!r}"
                    )
        # A "{{" that is not a well-formed reference would otherwise
        # be passed verbatim to a tool/model and fail confusingly.
        without_references = _RESULT_REFERENCE.sub("", step.argument)
        if "{{" in without_references:
            raise PlanValidationError(
                f"步骤 {step.step_id} 结果引用格式不合法，"
                "应为 {{step-id.result}}"
            )
        for ref in referenced_step_ids(step.argument):
            if ref not in step.depends_on and ref not in step.depends_on_any:
                raise PlanValidationError(
                    f"步骤 {step.step_id} 引用了 {ref} 的结果，"
                    "但未在 depends_on 或 depends_on_any 中声明"
                )
        earlier_ids.add(step.step_id)


_CALCULATOR_PATTERNS = (
    # Chinese commands may omit the space: 计算12*8 / 计算：12*8
    # The lookahead also allows a {{step-id.result}} reference so a
    # chain segment like 计算 {{step-1.result}} + 4 stays a tool step.
    re.compile(r"^计算\s*[:：]?\s*(?=[0-9(+\-.]|\{\{)\s*(.+)$"),
    re.compile(r"^calculate(?:\s+|\s*[:：]\s*)(.+)$", re.IGNORECASE),
)
_KNOWLEDGE_PATTERNS = (
    re.compile(r"^搜索知识库\s*[:：]?\s*(.+)$"),
    re.compile(r"^search\s+knowledge(?:\s+|\s*[:：]\s*)(.+)$", re.IGNORECASE),
)
_TEXT_STATS_PATTERNS = (
    re.compile(r"^统计文本\s*[:：]\s*(.+)$", re.DOTALL),
    re.compile(r"^text\s+stats\s*[:：]\s*(.+)$", re.IGNORECASE | re.DOTALL),
)
_UNIT_CONVERT_PATTERNS = (
    re.compile(r"^换算\s*[:：]?\s*(.+)$"),
    re.compile(r"^convert(?:\s+|\s*[:：]\s*)(.+)$", re.IGNORECASE),
)
_DATE_DIFF_PATTERNS = (
    re.compile(r"^日期差\s*[:：]?\s*(.+)$"),
    re.compile(r"^date\s+diff(?:\s+|\s*[:：]\s*)(.+)$", re.IGNORECASE),
)
# (patterns, tool name, explanation) tried in order after calculator
# and knowledge search; all are side-effect-free allowlisted tools.
_EXTRA_TOOL_PATTERNS = (
    (_TEXT_STATS_PATTERNS, "text_stats", "检测到文本统计任务，选择文本统计工具。"),
    (_UNIT_CONVERT_PATTERNS, "unit_convert", "检测到单位换算任务，选择单位换算工具。"),
    (_DATE_DIFF_PATTERNS, "date_diff", "检测到日期计算任务，选择日期工具。"),
)
# Explicit chain separator for multi-step tasks, e.g.
# "计算 12*8 -> 计算 {{step-1.result}} + 4". Spaces on both sides are
# required so a bare "->" inside a single task stays ordinary text.
_CHAIN_SEPARATOR = re.compile(r"\s+(?:->|→)\s+")


def _plan_segment(segment: str, step_id: str) -> PlanStep:
    for pattern in _CALCULATOR_PATTERNS:
        match = pattern.match(segment)
        if match and match.group(1).strip():
            argument = match.group(1).strip()
            return PlanStep(
                step_id=step_id,
                kind=StepKind.TOOL,
                tool_name="calculator",
                argument=argument,
                explanation="检测到计算任务，选择受限计算器。",
                depends_on=referenced_step_ids(argument),
            )
    for pattern in _KNOWLEDGE_PATTERNS:
        match = pattern.match(segment)
        if match and match.group(1).strip():
            argument = match.group(1).strip()
            return PlanStep(
                step_id=step_id,
                kind=StepKind.TOOL,
                tool_name="knowledge_search",
                argument=argument,
                explanation="检测到知识检索任务，选择知识库检索工具。",
                depends_on=referenced_step_ids(argument),
            )
    for patterns, tool_name, explanation in _EXTRA_TOOL_PATTERNS:
        for pattern in patterns:
            match = pattern.match(segment)
            if match and match.group(1).strip():
                argument = match.group(1).strip()
                return PlanStep(
                    step_id=step_id,
                    kind=StepKind.TOOL,
                    tool_name=tool_name,
                    argument=argument,
                    explanation=explanation,
                    depends_on=referenced_step_ids(argument),
                )
    return PlanStep(
        step_id=step_id,
        kind=StepKind.MODEL,
        argument=segment,
        explanation="未匹配到工具任务，交由语言模型直接回答。",
        depends_on=referenced_step_ids(segment),
    )


def make_plan(task: str) -> Plan:
    """A transparent rule-based planner for the MVP, not an autonomous LLM planner.

    A single task yields exactly one step, as before. Segments joined
    by ``" -> "`` (or ``" → "``) form a multi-step chain: each segment
    is planned by the same rules, gets id ``step-1``/``step-2``/...,
    and may consume an earlier result via ``{{step-N.result}}``,
    which also declares the dependency. Steps without a reference
    have no dependency but still run in listed order.
    """
    cleaned_task = task.strip()
    segments = [s.strip() for s in _CHAIN_SEPARATOR.split(cleaned_task)]
    segments = [s for s in segments if s]
    if not segments:
        segments = [cleaned_task]
    return Plan(
        task=cleaned_task,
        steps=[
            _plan_segment(segment, f"step-{index + 1}")
            for index, segment in enumerate(segments)
        ],
    )


def build_plan(task: str, step_specs: list[dict]) -> Plan:
    """Build a plan from caller-supplied step specs (POST /agent ``steps``).

    Each spec: ``kind`` (``tool``/``model``), ``argument``, optional
    ``step_id`` (defaults to ``step-N``), ``tool``, ``depends_on``,
    ``depends_on_any``, ``condition`` (``{step_id, operator, value}``),
    ``parallel_group`` and ``explanation``. Structural problems raise
    :class:`PlanValidationError`; full validation (allowlist,
    dependencies, step limit) still happens in :func:`validate_plan`
    before execution.
    """
    steps: list[PlanStep] = []
    for index, spec in enumerate(step_specs):
        if not isinstance(spec, dict):
            raise PlanValidationError(f"第 {index + 1} 个步骤必须是对象")
        try:
            kind = StepKind(spec.get("kind"))
        except ValueError:
            raise PlanValidationError(
                f"步骤类型不合法: {spec.get('kind')!r}"
            ) from None
        step_id = spec.get("step_id") or f"step-{index + 1}"
        tool_name = spec.get("tool") or None
        explanation = spec.get("explanation") or (
            f"执行工具 {tool_name}。" if kind is StepKind.TOOL else "交由语言模型回答。"
        )
        condition = None
        raw_condition = spec.get("condition")
        if raw_condition is not None:
            if not isinstance(raw_condition, dict) or set(raw_condition) - {
                "step_id", "operator", "value",
            }:
                raise PlanValidationError(
                    f"步骤 {step_id} 条件必须是 "
                    "{step_id, operator, value} 对象"
                )
            condition = StepCondition(
                step_id=raw_condition.get("step_id") or "",
                operator=raw_condition.get("operator") or "",
                value=raw_condition.get("value"),
            )
        steps.append(
            PlanStep(
                step_id=step_id,
                kind=kind,
                tool_name=tool_name,
                argument=spec.get("argument") or "",
                explanation=explanation,
                depends_on=list(spec.get("depends_on") or []),
                depends_on_any=list(spec.get("depends_on_any") or []),
                condition=condition,
                parallel_group=spec.get("parallel_group") or None,
            )
        )
    return Plan(task=task.strip(), steps=steps)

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


@dataclass
class PlanStep:
    """One executable step of a structured plan.

    ``depends_on`` lists ids of earlier steps that must succeed before
    this step runs. A step receives an earlier step's output by
    referencing it in ``argument`` as ``{{step-id.result}}``; every
    referenced step must also be declared in ``depends_on`` (enforced
    by :func:`validate_plan`), so data flow is always explicit.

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
    status: StepStatus = StepStatus.PENDING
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
            "explanation": self.explanation,
            "status": self.status.value,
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
        # A "{{" that is not a well-formed reference would otherwise
        # be passed verbatim to a tool/model and fail confusingly.
        without_references = _RESULT_REFERENCE.sub("", step.argument)
        if "{{" in without_references:
            raise PlanValidationError(
                f"步骤 {step.step_id} 结果引用格式不合法，"
                "应为 {{step-id.result}}"
            )
        for ref in referenced_step_ids(step.argument):
            if ref not in step.depends_on:
                raise PlanValidationError(
                    f"步骤 {step.step_id} 引用了 {ref} 的结果，"
                    "但未在 depends_on 中声明"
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
    ``step_id`` (defaults to ``step-N``), ``tool``, ``depends_on`` and
    ``explanation``. Structural problems raise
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
        steps.append(
            PlanStep(
                step_id=step_id,
                kind=kind,
                tool_name=tool_name,
                argument=spec.get("argument") or "",
                explanation=explanation,
                depends_on=list(spec.get("depends_on") or []),
            )
        )
    return Plan(task=task.strip(), steps=steps)

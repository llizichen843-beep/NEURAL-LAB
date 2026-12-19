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


@dataclass
class PlanStep:
    """One executable step of a structured plan.

    ``result``/``error``/``duration_ms`` are filled in by the executor;
    a freshly planned step is ``pending`` with all three unset.
    """

    step_id: str
    kind: StepKind
    argument: str
    explanation: str
    tool_name: str | None = None
    status: StepStatus = StepStatus.PENDING
    result: str | None = None
    error: str | None = None
    duration_ms: float | None = None

    def to_dict(self) -> dict:
        return {
            "step_id": self.step_id,
            "kind": self.kind.value,
            "tool": self.tool_name,
            "argument": self.argument,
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

    # Backward-compatible views of the first step (the rule-based planner
    # currently produces exactly one step).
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


_MAX_STEPS = 20
_MAX_ARGUMENT_LENGTH = 4000


def validate_plan(plan: Plan, allowed_tools: list[str]) -> None:
    """Reject malformed plans before any tool or model call runs."""
    if not plan.task or not plan.task.strip():
        raise PlanValidationError("计划任务不能为空")
    if not plan.steps:
        raise PlanValidationError("计划至少需要一个步骤")
    if len(plan.steps) > _MAX_STEPS:
        raise PlanValidationError(f"计划步骤数超过上限 {_MAX_STEPS}")
    seen_ids: set[str] = set()
    for step in plan.steps:
        if not step.step_id or not step.step_id.strip():
            raise PlanValidationError("步骤 id 不能为空")
        if step.step_id in seen_ids:
            raise PlanValidationError(f"步骤 id 重复: {step.step_id}")
        seen_ids.add(step.step_id)
        if not isinstance(step.kind, StepKind):
            raise PlanValidationError(f"步骤类型不合法: {step.kind!r}")
        if not step.argument or not step.argument.strip():
            raise PlanValidationError(f"步骤 {step.step_id} 参数不能为空")
        if len(step.argument) > _MAX_ARGUMENT_LENGTH:
            raise PlanValidationError(f"步骤 {step.step_id} 参数过长")
        if step.kind is StepKind.TOOL:
            if step.tool_name not in allowed_tools:
                raise PlanValidationError(f"工具未获准使用: {step.tool_name}")
        elif step.tool_name is not None:
            raise PlanValidationError(f"模型步骤 {step.step_id} 不应指定工具")


_CALCULATOR_PATTERNS = (
    # Chinese commands may omit the space: 计算12*8 / 计算：12*8
    re.compile(r"^计算\s*[:：]?\s*(?=[0-9(+\-.])\s*(.+)$"),
    re.compile(r"^calculate(?:\s+|\s*[:：]\s*)(.+)$", re.IGNORECASE),
)
_KNOWLEDGE_PATTERNS = (
    re.compile(r"^搜索知识库\s*[:：]?\s*(.+)$"),
    re.compile(r"^search\s+knowledge(?:\s+|\s*[:：]\s*)(.+)$", re.IGNORECASE),
)


def make_plan(task: str) -> Plan:
    """A transparent rule-based planner for the MVP, not an autonomous LLM planner."""
    cleaned_task = task.strip()
    for pattern in _CALCULATOR_PATTERNS:
        match = pattern.match(cleaned_task)
        if match and match.group(1).strip():
            return Plan(
                task=cleaned_task,
                steps=[
                    PlanStep(
                        step_id="step-1",
                        kind=StepKind.TOOL,
                        tool_name="calculator",
                        argument=match.group(1).strip(),
                        explanation="检测到计算任务，选择受限计算器。",
                    )
                ],
            )
    for pattern in _KNOWLEDGE_PATTERNS:
        match = pattern.match(cleaned_task)
        if match and match.group(1).strip():
            return Plan(
                task=cleaned_task,
                steps=[
                    PlanStep(
                        step_id="step-1",
                        kind=StepKind.TOOL,
                        tool_name="knowledge_search",
                        argument=match.group(1).strip(),
                        explanation="检测到知识检索任务，选择知识库检索工具。",
                    )
                ],
            )
    return Plan(
        task=cleaned_task,
        steps=[
            PlanStep(
                step_id="step-1",
                kind=StepKind.MODEL,
                argument=cleaned_task,
                explanation="未匹配到工具任务，交由语言模型直接回答。",
            )
        ],
    )

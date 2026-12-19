import asyncio
import time
import uuid
from contextlib import nullcontext

from agents import audit
from agents.planner import PlanStep, StepKind, StepStatus, make_plan, validate_plan
from agents.tools import ToolRegistry
from core.budget import BudgetExceededError


class AgentTimeoutError(TimeoutError):
    """A tool or model step exceeded its configured timeout."""


def _check_timeout(name: str, value: float) -> float:
    if not 0 < value <= 300:
        raise ValueError(f"{name} 必须在 0 到 300 秒之间")
    return value


class AgentExecutor:
    """Execute a validated structured plan step by step.

    Each step runs under its own timeout (tools in a worker thread,
    the model as an async call) and emits redacted audit events.
    Note: a timed-out tool thread cannot be killed; the caller stops
    waiting and the step is marked ``timed_out``, but the thread may
    finish in the background. The allowlisted tools are bounded and
    side-effect free, so this is safe for the current tool set.

    The whole run shares one per-run model-call budget (see
    core/budget.py): the guard is taken from the model router unless
    explicitly overridden, so every model step in the run counts
    toward the same run limits. A budget rejection/abort fails the
    step, emits a redacted ``budget_exceeded`` audit event, and
    propagates as :class:`BudgetExceededError` (HTTP 429).
    """

    def __init__(
        self,
        tools: ToolRegistry,
        model_router,
        tool_timeout_seconds: float = 10.0,
        model_timeout_seconds: float = 60.0,
        budget_guard=None,
    ):
        self.tools = tools
        self.model_router = model_router
        self.budget_guard = (
            budget_guard
            if budget_guard is not None
            else getattr(model_router, "budget_guard", None)
        )
        self.tool_timeout_seconds = _check_timeout(
            "AGENT_TOOL_TIMEOUT_SECONDS", tool_timeout_seconds
        )
        self.model_timeout_seconds = _check_timeout(
            "AGENT_MODEL_TIMEOUT_SECONDS", model_timeout_seconds
        )

    async def run(self, task: str) -> dict:
        run_id = uuid.uuid4().hex[:12]
        plan = make_plan(task)
        try:
            validate_plan(plan, self.tools.names())
        except ValueError as exc:
            audit.emit(
                "plan_rejected",
                run_id=run_id,
                error_type=type(exc).__name__,
                error=audit.redact(str(exc)),
                **audit.summarize_argument(task),
            )
            raise
        audit.emit(
            "plan_created",
            run_id=run_id,
            step_count=len(plan.steps),
            steps=[
                {"step_id": s.step_id, "kind": s.kind.value, "tool": s.tool_name}
                for s in plan.steps
            ],
            **audit.summarize_argument(task),
        )
        result = None
        run_scope = (
            self.budget_guard.run_scope()
            if self.budget_guard is not None
            else nullcontext()
        )
        with run_scope:
            for step in plan.steps:
                result = await self._run_step(run_id, step)
        audit.emit("run_completed", run_id=run_id, step_count=len(plan.steps))
        return {
            "task": task,
            "plan": plan.explanation,
            "tool": plan.tool_name,
            "result": result,
            "steps": [step.to_dict() for step in plan.steps],
        }

    async def _run_step(self, run_id: str, step: PlanStep) -> str:
        timeout = (
            self.tool_timeout_seconds
            if step.kind is StepKind.TOOL
            else self.model_timeout_seconds
        )
        step.status = StepStatus.RUNNING
        audit.emit(
            "step_started",
            run_id=run_id,
            step_id=step.step_id,
            kind=step.kind.value,
            tool=step.tool_name,
            timeout_seconds=timeout,
            **audit.summarize_argument(step.argument),
        )
        started = time.perf_counter()
        try:
            if step.kind is StepKind.TOOL:
                result = await asyncio.wait_for(
                    asyncio.to_thread(self.tools.run, step.tool_name, step.argument),
                    timeout=timeout,
                )
            else:
                result = await asyncio.wait_for(
                    self.model_router.generate(
                        step.argument,
                        system="你是 NEURAL-LAB 的研究助理。回答要清晰，区分事实与不确定内容。",
                    ),
                    timeout=timeout,
                )
        except (asyncio.TimeoutError, TimeoutError) as exc:
            step.status = StepStatus.TIMED_OUT
            step.duration_ms = (time.perf_counter() - started) * 1000
            step.error = f"{step.kind.value} 步骤超时（{timeout} 秒）"
            audit.emit(
                "step_timed_out",
                run_id=run_id,
                step_id=step.step_id,
                kind=step.kind.value,
                tool=step.tool_name,
                timeout_seconds=timeout,
                duration_ms=round(step.duration_ms, 3),
            )
            raise AgentTimeoutError(step.error) from exc
        except BudgetExceededError as exc:
            step.status = StepStatus.FAILED
            step.duration_ms = (time.perf_counter() - started) * 1000
            # Budget messages carry amounts only (no prompt/response
            # text or secrets), so they are safe to audit verbatim.
            step.error = str(exc)
            audit.emit(
                "budget_exceeded",
                run_id=run_id,
                step_id=step.step_id,
                kind=step.kind.value,
                tool=step.tool_name,
                code=exc.code,
                scope=exc.scope,
                resource=exc.resource,
                limit=exc.limit,
                used=exc.used,
                duration_ms=round(step.duration_ms, 3),
            )
            raise
        except Exception as exc:
            step.status = StepStatus.FAILED
            step.duration_ms = (time.perf_counter() - started) * 1000
            step.error = audit.redact(str(exc))
            audit.emit(
                "step_failed",
                run_id=run_id,
                step_id=step.step_id,
                kind=step.kind.value,
                tool=step.tool_name,
                error_type=type(exc).__name__,
                error=step.error,
                duration_ms=round(step.duration_ms, 3),
            )
            raise
        step.status = StepStatus.SUCCEEDED
        step.result = result
        step.duration_ms = (time.perf_counter() - started) * 1000
        audit.emit(
            "step_succeeded",
            run_id=run_id,
            step_id=step.step_id,
            kind=step.kind.value,
            tool=step.tool_name,
            result_length=len(result),
            duration_ms=round(step.duration_ms, 3),
        )
        return result

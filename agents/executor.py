import asyncio
import time
import uuid
from contextlib import nullcontext

from agents import audit
from agents.planner import (
    MAX_ARGUMENT_LENGTH,
    MAX_STEPS,
    Plan,
    PlanStep,
    PlanValidationError,
    StepKind,
    StepStatus,
    build_plan,
    make_plan,
    resolve_argument,
    validate_plan,
)
from agents.tools import ToolRegistry
from core.budget import BudgetExceededError


class AgentTimeoutError(TimeoutError):
    """A tool or model step exceeded its configured timeout."""


def _check_timeout(name: str, value: float) -> float:
    if not 0 < value <= 300:
        raise ValueError(f"{name} 必须在 0 到 300 秒之间")
    return value


def _check_max_steps(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("AGENT_MAX_STEPS 必须是整数")
    if not 1 <= value <= MAX_STEPS:
        raise ValueError(f"AGENT_MAX_STEPS 必须在 1 到 {MAX_STEPS} 之间")
    return value


class AgentExecutor:
    """Execute a validated structured plan step by step.

    Steps run sequentially in listed order. A step may consume an
    earlier step's output via ``{{step-id.result}}`` in its argument
    (the referenced step must be declared in ``depends_on``; see
    agents/planner.py). Each step runs under its own timeout (tools
    in a worker thread, the model as an async call) and emits
    redacted audit events; the audit summary is taken from the
    *resolved* argument, so a substituted earlier result is redacted
    and truncated exactly like caller-supplied text. Note: a
    timed-out tool thread cannot be killed; the caller stops waiting
    and the step is marked ``timed_out``, but the thread may finish
    in the background. The allowlisted tools are bounded and
    side-effect free, so this is safe for the current tool set.

    Failure semantics are fail-fast: the first step that fails, times
    out, or exceeds the budget aborts the run -- every later step is
    marked ``skipped`` and never executes, a redacted ``run_aborted``
    audit event is emitted, and the original exception propagates
    (timeout -> HTTP 504, budget -> 429, validation/tool errors ->
    400), preserving the single-step error contract. The aborted
    plan is attached to the exception as ``exc.plan`` so callers can
    inspect per-step statuses; HTTP responses keep their old shape.

    The whole run shares one per-run model-call budget (see
    core/budget.py): the guard is taken from the model router unless
    explicitly overridden, so every model step in the run counts
    toward the same run limits. Unknown token/cost usage keeps the
    budget guard's existing semantics (never counted as zero). A
    budget rejection/abort fails the step, emits a redacted
    ``budget_exceeded`` audit event, and propagates as
    :class:`BudgetExceededError` (HTTP 429).

    At most ``max_steps`` steps may run in one plan (default and
    hard ceiling ``MAX_STEPS``); longer plans are rejected during
    validation, before any tool or model call.
    """

    def __init__(
        self,
        tools: ToolRegistry,
        model_router,
        tool_timeout_seconds: float = 10.0,
        model_timeout_seconds: float = 60.0,
        budget_guard=None,
        max_steps: int = MAX_STEPS,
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
        self.max_steps = _check_max_steps(max_steps)

    async def run(self, task: str, steps: list[dict] | None = None) -> dict:
        """Run ``task`` as a rule-planned chain, or explicit ``steps``.

        Without ``steps`` the task is planned by
        :func:`agents.planner.make_plan` (one step, or several when
        joined by ``" -> "``). With ``steps`` the caller supplies the
        structured plan directly (see
        :func:`agents.planner.build_plan`); ``task`` remains the
        plan's label, keeping the request/response contract unchanged.
        """
        if steps is not None:
            try:
                plan = build_plan(task, steps)
            except ValueError as exc:
                self._audit_plan_rejected(task, exc)
                raise
        else:
            plan = make_plan(task)
        return await self._execute(plan, task)

    async def run_plan(self, plan: Plan) -> dict:
        """Execute a hand-built plan (same validation/abort semantics)."""
        return await self._execute(plan, plan.task)

    def _audit_plan_rejected(self, task: str, exc: ValueError) -> str:
        run_id = uuid.uuid4().hex[:12]
        audit.emit(
            "plan_rejected",
            run_id=run_id,
            error_type=type(exc).__name__,
            error=audit.redact(str(exc)),
            **audit.summarize_argument(task),
        )
        return run_id

    async def _execute(self, plan: Plan, task: str) -> dict:
        run_id = uuid.uuid4().hex[:12]
        try:
            validate_plan(plan, self.tools.names(), max_steps=self.max_steps)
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
                {
                    "step_id": s.step_id,
                    "kind": s.kind.value,
                    "tool": s.tool_name,
                    "depends_on": list(s.depends_on),
                }
                for s in plan.steps
            ],
            **audit.summarize_argument(task),
        )
        results: dict[str, str] = {}
        result = None
        run_scope = (
            self.budget_guard.run_scope()
            if self.budget_guard is not None
            else nullcontext()
        )
        with run_scope:
            for step in plan.steps:
                try:
                    result = await self._run_step(run_id, step, results)
                except BaseException as exc:
                    skipped = [
                        s.step_id
                        for s in plan.steps
                        if s.status is StepStatus.PENDING
                    ]
                    for s in plan.steps:
                        if s.status is StepStatus.PENDING:
                            s.status = StepStatus.SKIPPED
                    audit.emit(
                        "run_aborted",
                        run_id=run_id,
                        failed_step_id=step.step_id,
                        error_type=type(exc).__name__,
                        skipped_step_ids=skipped,
                    )
                    # Let programmatic callers inspect step statuses
                    # without changing the exception type or the
                    # HTTP error shape built from it.
                    try:
                        exc.plan = plan  # type: ignore[attr-defined]
                    except Exception:
                        pass
                    raise
                results[step.step_id] = result
        audit.emit("run_completed", run_id=run_id, step_count=len(plan.steps))
        return {
            "task": task,
            "plan": plan.explanation,
            "tool": plan.tool_name,
            "result": result,
            "steps": [step.to_dict() for step in plan.steps],
        }

    async def _run_step(
        self, run_id: str, step: PlanStep, results: dict[str, str]
    ) -> str:
        timeout = (
            self.tool_timeout_seconds
            if step.kind is StepKind.TOOL
            else self.model_timeout_seconds
        )
        step.status = StepStatus.RUNNING
        started = time.perf_counter()
        try:
            missing = [dep for dep in step.depends_on if dep not in results]
            if missing:
                raise PlanValidationError(
                    f"步骤 {step.step_id} 的依赖尚未成功: {', '.join(missing)}"
                )
            resolved = resolve_argument(step.argument, results)
            if len(resolved) > MAX_ARGUMENT_LENGTH:
                raise PlanValidationError(
                    f"步骤 {step.step_id} 参数在代入上一步结果后过长"
                )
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
        step.resolved_argument = resolved
        audit.emit(
            "step_started",
            run_id=run_id,
            step_id=step.step_id,
            kind=step.kind.value,
            tool=step.tool_name,
            depends_on=list(step.depends_on),
            timeout_seconds=timeout,
            **audit.summarize_argument(resolved),
        )
        try:
            if step.kind is StepKind.TOOL:
                result = await asyncio.wait_for(
                    asyncio.to_thread(self.tools.run, step.tool_name, resolved),
                    timeout=timeout,
                )
            else:
                result = await asyncio.wait_for(
                    self.model_router.generate(
                        resolved,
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

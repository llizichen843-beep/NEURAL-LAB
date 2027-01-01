import asyncio
import logging
import time
from typing import AsyncIterator

from core.budget import BudgetExceededError, BudgetGuard, BudgetLimits
from core.llm_engine import LLMProvider, MockProvider, OpenAICompatibleProvider
from core.identity import current_user_id
from core.usage import PriceTable, UsageRecorder

logger = logging.getLogger("neural_lab.model_router")


class ModelRouter:
    """Route generation to the configured provider and record usage.

    All model calls in the app (``/chat`` and the agent model step)
    go through :meth:`generate`, so timing, recording and budget
    enforcement live here exactly once. Records hold lengths and
    provider-reported token counts only -- never prompt/response
    text or credentials -- and a failed or timed-out call is recorded
    (by error type) before the exception propagates unchanged.

    The budget guard (core/budget.py) reserves the call before the
    provider is contacted and settles token/cost usage afterwards;
    a budget-rejected call never reaches the provider and is not
    recorded as a provider call, while a call aborted after settling
    over a token/cost limit *is* recorded (it really happened) and
    its result is discarded.
    """

    def __init__(
        self,
        provider: LLMProvider,
        usage_recorder: UsageRecorder | None = None,
        budget_guard: BudgetGuard | None = None,
    ):
        self.provider = provider
        self.usage_recorder = usage_recorder or UsageRecorder()
        if budget_guard is None:
            budget_guard = BudgetGuard(
                price_table=self.usage_recorder.price_table
            )
        self.budget_guard = budget_guard

    async def generate(
        self, prompt: str, system: str | None = None,
        user_id: str | None = None,
    ) -> str:
        # Inside an agent run this reuses the run's budget; a bare
        # call gets a fresh single-call run scope. Usage and the
        # budget window are attributed to the authenticated user.
        user_id = user_id or current_user_id()
        with self.budget_guard.run_scope(user_id):
            return await self._generate(prompt, system=system, user_id=user_id)

    async def _generate(
        self, prompt: str, system: str | None = None,
        user_id: str | None = None,
    ) -> str:
        user_id = user_id or current_user_id()
        self.budget_guard.begin_call(
            provider=self.provider.name,
            model=self.provider.model,
            prompt_chars=len(prompt),
            user_id=user_id,
        )
        started = time.perf_counter()
        try:
            result = await self.provider.generate_detailed(
                prompt, system=system
            )
        except BaseException as exc:
            try:
                self.usage_recorder.record(
                    provider=self.provider.name,
                    model=self.provider.model,
                    duration_ms=(time.perf_counter() - started) * 1000,
                    success=False,
                    error_type=type(exc).__name__,
                    prompt_chars=len(prompt),
                    user_id=user_id,
                )
                self.budget_guard.settle_failed_call(user_id)
            except Exception:
                # Accounting persistence failed; log it (content-free)
                # but never mask the provider's original error.
                logger.exception(
                    "failed to record failed model call provider=%s model=%s",
                    self.provider.name,
                    self.provider.model,
                )
            raise
        record = self.usage_recorder.record(
            provider=self.provider.name,
            model=self.provider.model,
            duration_ms=(time.perf_counter() - started) * 1000,
            success=True,
            prompt_chars=len(prompt),
            response_chars=len(result.text),
            usage=result.usage,
            user_id=user_id,
        )
        # Raises BudgetExceededError if this call pushed a scope over
        # its token/cost limit (or usage is unknown under "reject").
        self.budget_guard.settle_call(
            provider=self.provider.name,
            model=self.provider.model,
            prompt_chars=len(prompt),
            usage=result.usage,
            estimated_cost=record.estimated_cost,
            cost_currency=record.cost_currency,
            user_id=user_id,
        )
        return result.text


    async def generate_stream(
        self, prompt: str, system: str | None = None,
        user_id: str | None = None,
    ) -> AsyncIterator[dict]:
        """Yield start/delta/done|error events for one streamed call.

        Budget reservation happens before the provider is contacted
        (a rejected call yields only an error event and never reaches
        the provider); token/cost settle after the stream ends, with
        the same fail-closed unknown-usage semantics as generate().
        Providers without native streaming are honestly labelled
        ``simulated``: the full answer is generated first, then
        chunked. Usage/audit records hold lengths and error types
        only. Client disconnect (generator close/cancel) records a
        failed call and settles it as failed, like a provider error.
        A stream that ends with no (or only whitespace) text is also
        a provider error, matching the non-streaming empty-content
        rejection: no ``done`` is emitted, so nothing is persisted.
        """
        native = bool(getattr(self.provider, "supports_streaming", False))
        user_id = user_id or current_user_id()
        with self.budget_guard.run_scope(user_id):
            try:
                self.budget_guard.begin_call(
                    provider=self.provider.name,
                    model=self.provider.model,
                    prompt_chars=len(prompt),
                    user_id=user_id,
                )
            except BudgetExceededError as exc:
                yield {"type": "error", "code": "budget_exceeded",
                       "detail": exc.to_detail()}
                return
            yield {"type": "start",
                   "streaming": "native" if native else "simulated",
                   "provider": self.provider.name,
                   "model": self.provider.model}
            started = time.perf_counter()
            parts: list[str] = []
            usage = None
            try:
                if native:
                    async for chunk in self.provider.stream(prompt, system=system):
                        if chunk.usage is not None:
                            usage = chunk.usage
                        if chunk.text:
                            parts.append(chunk.text)
                            yield {"type": "delta", "delta": chunk.text}
                else:
                    result = await self.provider.generate_detailed(prompt, system=system)
                    usage = result.usage
                    for i in range(0, len(result.text), 40):
                        piece = result.text[i:i + 40]
                        parts.append(piece)
                        yield {"type": "delta", "delta": piece}
            except BaseException as exc:
                # Includes CancelledError/GeneratorExit on disconnect.
                try:
                    self.usage_recorder.record(
                        provider=self.provider.name, model=self.provider.model,
                        duration_ms=(time.perf_counter() - started) * 1000,
                        success=False, error_type=type(exc).__name__,
                        prompt_chars=len(prompt),
                        response_chars=sum(len(x) for x in parts),
                        user_id=user_id,
                    )
                    self.budget_guard.settle_failed_call(user_id)
                except Exception:
                    logger.exception(
                        "failed to record failed streamed call provider=%s model=%s",
                        self.provider.name, self.provider.model)
                if isinstance(exc, (asyncio.CancelledError, GeneratorExit)):
                    raise
                yield {"type": "error", "code": "provider_error",
                       "error_type": type(exc).__name__}
                return
            answer = "".join(parts)
            if not answer.strip():
                # Mirror the non-streaming contract (empty content is
                # a provider failure, never a successful answer): a
                # stream that ends with no text -- e.g. an upstream
                # error event a provider swallowed, or a usage-only
                # reply -- must not emit "done", or callers would
                # persist an empty assistant message and the call
                # would be recorded and settled as a success.
                try:
                    self.usage_recorder.record(
                        provider=self.provider.name, model=self.provider.model,
                        duration_ms=(time.perf_counter() - started) * 1000,
                        success=False, error_type="EmptyStreamError",
                        prompt_chars=len(prompt),
                        response_chars=len(answer),
                        user_id=user_id,
                    )
                    self.budget_guard.settle_failed_call(user_id)
                except Exception:
                    logger.exception(
                        "failed to record empty streamed call provider=%s model=%s",
                        self.provider.name, self.provider.model)
                yield {"type": "error", "code": "provider_error",
                       "error_type": "EmptyStreamError"}
                return
            record = self.usage_recorder.record(
                provider=self.provider.name, model=self.provider.model,
                duration_ms=(time.perf_counter() - started) * 1000,
                success=True, prompt_chars=len(prompt),
                response_chars=len(answer), usage=usage, user_id=user_id)
            try:
                self.budget_guard.settle_call(
                    provider=self.provider.name, model=self.provider.model,
                    prompt_chars=len(prompt), usage=usage,
                    estimated_cost=record.estimated_cost,
                    cost_currency=record.cost_currency,
                    user_id=user_id)
            except BudgetExceededError as exc:
                # Deltas already sent cannot be unsent; report the
                # abort explicitly and do not emit done (callers must
                # not persist the answer).
                yield {"type": "error", "code": "budget_exceeded",
                       "detail": exc.to_detail()}
                return
            yield {"type": "done", "answer": answer,
                   "provider": self.provider.name}

    def usage_summary(self, user_id: str | None = None) -> dict:
        # Per-user isolation: only the caller's own records/window.
        user_id = user_id or current_user_id()
        summary = self.usage_recorder.summary(user_id=user_id)
        summary["budget"] = self.budget_guard.status(user_id=user_id)
        return summary


def build_model_router(settings) -> ModelRouter:
    provider_name = settings.llm_provider.strip().lower()
    if provider_name == "mock":
        provider = MockProvider()
    elif provider_name == "openai_compatible":
        provider = OpenAICompatibleProvider(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            model=settings.llm_model,
            timeout=settings.llm_timeout_seconds,
        )
    else:
        raise ValueError(f"不支持的 LLM_PROVIDER: {settings.llm_provider}")
    # Raises ValueError on malformed LLM_PRICING_JSON so bad pricing
    # configuration fails at startup, not as wrong costs later.
    price_table = PriceTable.from_json(settings.llm_pricing_json)
    # Usage records and the budget window persist in the same
    # DATABASE_PATH SQLite file as conversation memory / knowledge
    # chunks, so both survive restarts (bounded by USAGE_MAX_RECORDS
    # for records; the window rolls by BUDGET_WINDOW_SECONDS).
    recorder = UsageRecorder(
        price_table=price_table,
        max_records=settings.usage_max_records,
        database_path=settings.database_path,
    )
    return ModelRouter(
        provider,
        usage_recorder=recorder,
        budget_guard=_build_budget_guard(settings, price_table),
    )


def _limit_or_none(value):
    """Config convention: 0 means the limit is not configured."""
    return value if value else None


def _build_budget_guard(settings, price_table: PriceTable) -> BudgetGuard:
    run_limits = BudgetLimits(
        max_calls=_limit_or_none(settings.budget_run_max_calls),
        max_tokens=_limit_or_none(settings.budget_run_max_tokens),
        max_cost=_limit_or_none(settings.budget_run_max_cost),
    )
    window_limits = BudgetLimits(
        max_calls=_limit_or_none(settings.budget_window_max_calls),
        max_tokens=_limit_or_none(settings.budget_window_max_tokens),
        max_cost=_limit_or_none(settings.budget_window_max_cost),
    )
    cost_currency = settings.budget_currency or None
    if (
        cost_currency is None
        and (run_limits.max_cost is not None or window_limits.max_cost is not None)
    ):
        currencies = price_table.currencies()
        if len(currencies) == 1:
            cost_currency = next(iter(currencies))
        elif len(currencies) > 1:
            # Summing costs across currencies into one budget would be
            # meaningless; fail at startup until the operator picks
            # the denomination explicitly.
            raise ValueError(
                "LLM_PRICING_JSON 含多种币种 "
                f"({', '.join(sorted(currencies))}) 且设置了成本预算，"
                "请设置 BUDGET_CURRENCY 指定预算币种"
            )
        # No prices configured: currency stays unknown and every cost
        # is unknown, governed by BUDGET_UNKNOWN_COST_POLICY.
    return BudgetGuard(
        run_limits=run_limits,
        window_limits=window_limits,
        window_seconds=settings.budget_window_seconds,
        unknown_token_policy=settings.budget_unknown_token_policy,
        unknown_cost_policy=settings.budget_unknown_cost_policy,
        cost_currency=cost_currency,
        price_table=price_table,
        database_path=settings.database_path,
    )

import time

from core.llm_engine import LLMProvider, MockProvider, OpenAICompatibleProvider
from core.usage import PriceTable, UsageRecorder


class ModelRouter:
    """Route generation to the configured provider and record usage.

    All model calls in the app (``/chat`` and the agent model step)
    go through :meth:`generate`, so timing and recording live here
    exactly once. Records hold lengths and provider-reported token
    counts only -- never prompt/response text or credentials -- and a
    failed or timed-out call is recorded (by error type) before the
    exception propagates unchanged.
    """

    def __init__(
        self,
        provider: LLMProvider,
        usage_recorder: UsageRecorder | None = None,
    ):
        self.provider = provider
        self.usage_recorder = usage_recorder or UsageRecorder()

    async def generate(self, prompt: str, system: str | None = None) -> str:
        started = time.perf_counter()
        try:
            result = await self.provider.generate_detailed(
                prompt, system=system
            )
        except BaseException as exc:
            self.usage_recorder.record(
                provider=self.provider.name,
                model=self.provider.model,
                duration_ms=(time.perf_counter() - started) * 1000,
                success=False,
                error_type=type(exc).__name__,
                prompt_chars=len(prompt),
            )
            raise
        self.usage_recorder.record(
            provider=self.provider.name,
            model=self.provider.model,
            duration_ms=(time.perf_counter() - started) * 1000,
            success=True,
            prompt_chars=len(prompt),
            response_chars=len(result.text),
            usage=result.usage,
        )
        return result.text

    def usage_summary(self) -> dict:
        return self.usage_recorder.summary()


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
    recorder = UsageRecorder(
        price_table=price_table,
        max_records=settings.usage_max_records,
    )
    return ModelRouter(provider, usage_recorder=recorder)

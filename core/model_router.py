from core.llm_engine import LLMProvider, MockProvider, OpenAICompatibleProvider


class ModelRouter:
    def __init__(self, provider: LLMProvider):
        self.provider = provider

    async def generate(self, prompt: str, system: str | None = None) -> str:
        return await self.provider.generate(prompt, system=system)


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
    return ModelRouter(provider)

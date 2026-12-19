from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "NEURAL-LAB"
    app_env: str = "development"
    database_path: str = "./data/neural_lab.db"
    llm_provider: str = "mock"
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    llm_timeout_seconds: float = Field(default=30.0, gt=0, le=300)
    # Inbound API authentication. Empty (the default) disables auth for
    # local development; set API_KEY to a long random secret before
    # exposing the service. Distinct from LLM_API_KEY (outbound).
    api_key: str = ""
    # Per-client-IP fixed-window rate limit (see app/security.py).
    rate_limit_enabled: bool = True
    rate_limit_requests: int = Field(default=120, ge=1, le=100_000)
    rate_limit_window_seconds: int = Field(default=60, ge=1, le=86_400)
    # Per-step agent timeouts (see agents/executor.py). A step that
    # exceeds its budget fails the request with 504. To surface model
    # timeouts as 504 before the provider's own HTTP timeout fires,
    # keep AGENT_MODEL_TIMEOUT_SECONDS below LLM_TIMEOUT_SECONDS.
    agent_tool_timeout_seconds: float = Field(default=10.0, gt=0, le=300)
    agent_model_timeout_seconds: float = Field(default=60.0, gt=0, le=300)
    # Provider cost/latency recording (see core/usage.py). Empty
    # LLM_PRICING_JSON (the default) means no prices are known: calls
    # still record duration and provider-reported tokens, but cost
    # stays unknown -- prices are never invented. To enable cost
    # estimates, configure real prices per 1,000 tokens, e.g.
    # {"openai_compatible/gpt-4o-mini": {"input_per_1k_tokens": 0.00015,
    #  "output_per_1k_tokens": 0.0006, "currency": "USD"}}
    llm_pricing_json: str = ""
    # Bounded in-memory usage records kept for GET /usage.
    usage_max_records: int = Field(default=1000, ge=1, le=100_000)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @field_validator(
        "app_name", "app_env", "database_path", "llm_base_url", "llm_model",
        mode="before",
    )
    @classmethod
    def _require_non_blank(cls, value):
        if isinstance(value, str):
            value = value.strip()
            if not value:
                raise ValueError("配置值不能为空")
        return value

    @field_validator("llm_provider", mode="before")
    @classmethod
    def _normalize_provider(cls, value):
        if isinstance(value, str):
            value = value.strip().lower()
            if not value:
                raise ValueError("LLM_PROVIDER 不能为空")
        return value

    @field_validator("api_key", mode="before")
    @classmethod
    def _strip_inbound_api_key(cls, value):
        # Blank means "auth disabled", so unlike other settings an empty
        # value is valid here; surrounding whitespace is never significant.
        return value.strip() if isinstance(value, str) else value

    @field_validator("llm_api_key", mode="before")
    @classmethod
    def _strip_api_key(cls, value):
        return value.strip() if isinstance(value, str) else value


@lru_cache
def get_settings() -> Settings:
    return Settings()

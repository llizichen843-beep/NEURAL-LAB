from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator, model_validator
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
    # Multi-user inbound auth (see core/users.py): JSON object mapping
    # user id -> key, or -> {"sha256": "<hex digest>"} for pre-hashed
    # keys. Each user gets isolated usage records and budget window.
    # The single API_KEY above keeps working as user "default"; with
    # neither configured auth is disabled (local mode, user "local").
    api_users_json: str = ""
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
    # Maximum steps in one agent plan (multi-step tool chain).
    # Plans longer than this are rejected before any tool/model call;
    # 20 is also the hard ceiling in agents/planner.py.
    agent_max_steps: int = Field(default=20, ge=1, le=20)
    # Provider cost/latency recording (see core/usage.py). Empty
    # LLM_PRICING_JSON (the default) means no prices are known: calls
    # still record duration and provider-reported tokens, but cost
    # stays unknown -- prices are never invented. To enable cost
    # estimates, configure real prices per 1,000 tokens, e.g.
    # {"openai_compatible/gpt-4o-mini": {"input_per_1k_tokens": 0.00015,
    #  "output_per_1k_tokens": 0.0006, "currency": "USD"}}
    llm_pricing_json: str = ""
    # Bounded usage records kept for GET /usage, persisted in the
    # DATABASE_PATH SQLite file (oldest pruned beyond this bound).
    usage_max_records: int = Field(default=1000, ge=1, le=100_000)
    # Model-call budget guard (see core/budget.py). Every limit is
    # opt-in: 0 (the default) means unlimited. BUDGET_RUN_* caps one
    # agent run (all model steps) or one /chat call; BUDGET_WINDOW_*
    # caps all model calls in a fixed window whose state persists in
    # DATABASE_PATH across restarts. Exceeding a limit
    # rejects/aborts the call with 429 {"detail": {"code":
    # "budget_exceeded", ...}}. Token/cost usage is only known after
    # the provider responds, so enforcement is at call boundaries.
    budget_run_max_calls: int = Field(default=0, ge=0, le=1_000_000)
    budget_run_max_tokens: int = Field(default=0, ge=0, le=10**12)
    budget_run_max_cost: float = Field(
        default=0.0, ge=0, allow_inf_nan=False
    )
    budget_window_seconds: float = Field(
        default=3600.0, gt=0, le=2_592_000, allow_inf_nan=False
    )
    budget_window_max_calls: int = Field(default=0, ge=0, le=1_000_000)
    budget_window_max_tokens: int = Field(default=0, ge=0, le=10**12)
    budget_window_max_cost: float = Field(
        default=0.0, ge=0, allow_inf_nan=False
    )
    # Currency the cost limits are denominated in. Empty means: derive
    # it from LLM_PRICING_JSON when that table uses exactly one
    # currency; with several currencies and a cost limit set, startup
    # fails until BUDGET_CURRENCY disambiguates. Costs in other
    # currencies count as unknown for budget purposes.
    budget_currency: str = ""
    # What to do when usage cannot be known (provider reported no
    # tokens, or cost cannot be computed). "reject" (default) fails
    # closed; "allow" lets the call through and the limit then bounds
    # only the known portion -- unknown usage is never counted as
    # zero-cost coverage. Only relevant when the matching limit is set.
    budget_unknown_token_policy: Literal["allow", "reject"] = "reject"
    budget_unknown_cost_policy: Literal["allow", "reject"] = "reject"
    # Hybrid retrieval embeddings (see rag/embeddings.py). "hashing"
    # (default) is a deterministic offline subword vector fused with
    # TF-IDF -- not a neural model. "openai_compatible" calls a real
    # embedding model at EMBEDDING_BASE_URL (default: LLM_BASE_URL)
    # with EMBEDDING_API_KEY (default: LLM_API_KEY); EMBEDDING_MODEL
    # is then required and startup fails without it. "none" restores
    # the pure TF-IDF baseline exactly. Provider failures surface as
    # errors, never a silent fallback.
    embedding_provider: Literal["hashing", "openai_compatible", "none"] = (
        "hashing"
    )
    embedding_weight: float = Field(
        default=0.5, ge=0, le=1, allow_inf_nan=False
    )
    embedding_dimension: int = Field(default=384, ge=16, le=8192)
    embedding_base_url: str = ""
    embedding_api_key: str = ""
    embedding_model: str = ""
    embedding_timeout_seconds: float = Field(default=30.0, gt=0, le=300)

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

    @field_validator(
        "llm_timeout_seconds",
        "rate_limit_requests",
        "rate_limit_window_seconds",
        "agent_tool_timeout_seconds",
        "agent_model_timeout_seconds",
        "agent_max_steps",
        "usage_max_records",
        "budget_run_max_calls",
        "budget_run_max_tokens",
        "budget_run_max_cost",
        "budget_window_seconds",
        "budget_window_max_calls",
        "budget_window_max_tokens",
        "budget_window_max_cost",
        "embedding_weight",
        "embedding_dimension",
        "embedding_timeout_seconds",
        mode="before",
    )
    @classmethod
    def _reject_bool_numeric(cls, value):
        # bool is an int subclass and pydantic would coerce it
        # silently: True means a 1-second timeout / 1 agent step /
        # pure-embedding retrieval, False means an unlimited budget
        # or pure TF-IDF. Environment values arrive as strings and
        # are unaffected; only programmatic bools are rejected,
        # matching every other numeric entry point in the codebase.
        if isinstance(value, bool):
            raise ValueError("配置数值不能是布尔值")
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

    @field_validator("api_users_json", mode="before")
    @classmethod
    def _strip_api_users_json(cls, value):
        return value.strip() if isinstance(value, str) else value

    @model_validator(mode="after")
    def _validate_user_keys(self):
        # Fail at startup on malformed multi-user config instead of
        # silently locking everyone out (or letting everyone in).
        from core.users import parse_user_keys

        parse_user_keys(self.api_key, self.api_users_json)
        return self

    @field_validator("embedding_provider", mode="before")
    @classmethod
    def _normalize_embedding_provider(cls, value):
        return value.strip().lower() if isinstance(value, str) else value

    @field_validator(
        "embedding_base_url", "embedding_api_key", "embedding_model",
        mode="before",
    )
    @classmethod
    def _strip_embedding_fields(cls, value):
        return value.strip() if isinstance(value, str) else value

    @model_validator(mode="after")
    def _validate_embedding_config(self):
        if self.embedding_provider == "openai_compatible" and (
            not self.embedding_model
            or not (self.embedding_api_key or self.llm_api_key)
        ):
            raise ValueError(
                "EMBEDDING_PROVIDER=openai_compatible 需要配置 "
                "EMBEDDING_MODEL 与 EMBEDDING_API_KEY（或 LLM_API_KEY）"
            )
        return self

    @field_validator("llm_api_key", mode="before")
    @classmethod
    def _strip_api_key(cls, value):
        return value.strip() if isinstance(value, str) else value

    @field_validator("budget_currency", mode="before")
    @classmethod
    def _strip_budget_currency(cls, value):
        # Blank means "derive from the price table" (see above).
        return value.strip() if isinstance(value, str) else value

    @field_validator(
        "budget_unknown_token_policy", "budget_unknown_cost_policy",
        mode="before",
    )
    @classmethod
    def _normalize_budget_policy(cls, value):
        return value.strip().lower() if isinstance(value, str) else value


@lru_cache
def get_settings() -> Settings:
    return Settings()

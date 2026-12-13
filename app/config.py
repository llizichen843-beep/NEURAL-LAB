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

    @field_validator("llm_api_key", mode="before")
    @classmethod
    def _strip_api_key(cls, value):
        return value.strip() if isinstance(value, str) else value


@lru_cache
def get_settings() -> Settings:
    return Settings()

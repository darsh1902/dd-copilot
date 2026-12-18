"""Application settings, loaded from the environment (and `.env`) via pydantic-settings."""

from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from core.domain import ReasoningEffort


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,  # blank values in .env fall back to defaults
        extra="ignore",
    )

    # SecretStr keeps the key out of reprs and logs.
    openai_api_key: SecretStr
    model_name: str = "gpt-6-luna"
    max_doc_tokens: int = Field(default=300_000, gt=0)

    reasoning_effort_extraction: ReasoningEffort = "low"
    reasoning_effort_analysis: ReasoningEffort = "medium"

    request_timeout_s: float = Field(default=120.0, gt=0)
    max_attempts: int = Field(default=4, ge=1)

    # USD per 1M tokens. No defaults: prices must come from the user's config, not be guessed.
    input_cost_per_mtok: float | None = Field(default=None, ge=0)
    cached_input_cost_per_mtok: float | None = Field(default=None, ge=0)
    output_cost_per_mtok: float | None = Field(default=None, ge=0)


@lru_cache
def get_settings() -> Settings:
    return Settings()  # values come from the environment

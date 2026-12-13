"""Application settings, read from environment variables (and an optional .env file).

The app fails fast at startup: if a required variable is missing or invalid,
`load_settings` raises ConfigError with one readable message naming every problem.
"""

from functools import lru_cache
from pathlib import Path
from typing import Self

from pydantic import Field, SecretStr, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ConfigError(RuntimeError):
    """Raised when the environment does not hold a valid configuration."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,  # `GROQ_API_KEY=` in .env means "not set"
        extra="ignore",
    )

    # Required
    database_url: str
    redis_url: str
    admin_token: SecretStr = Field(min_length=16)

    # Providers: at least one key is required (checked below).
    groq_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None

    # Provider API base URLs (override for a proxy or the offline mock server)
    groq_base_url: str = "https://api.groq.com/openai/v1"
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"

    # Optional
    log_level: str = "INFO"
    models_config_path: Path = Path("models.yaml")
    provider_timeout_seconds: float = Field(default=30.0, gt=0, le=300)
    # Retries per provider for timeouts/429/5xx, before trying the fallback model.
    provider_max_retries: int = Field(default=2, ge=0, le=5)
    retry_base_delay_seconds: float = Field(default=0.5, ge=0, le=10)
    retry_max_delay_seconds: float = Field(default=4.0, ge=0, le=60)
    # Circuit breaker: skip a provider for a cooldown after this many failures in a row.
    circuit_failure_threshold: int = Field(default=5, ge=1, le=100)
    circuit_cooldown_seconds: float = Field(default=30.0, gt=0, le=3600)
    # Response cache
    exact_cache_enabled: bool = True
    cache_ttl_seconds: int = Field(default=3600, ge=1)
    # Off: each API key has its own cache, so one app never sees another app's answers.
    cache_shared_across_keys: bool = False
    # Semantic cache (needs GEMINI_API_KEY for embeddings)
    semantic_cache_enabled: bool = True
    # Cosine similarity needed for a hit. High on purpose: "capital of France?" and
    # "capital of Germany?" can be close. Tune with the benchmark script.
    semantic_cache_threshold: float = Field(default=0.95, gt=0, le=1)
    embedding_model: str = "gemini-embedding-2"
    # Default per-key limits (a key can override them)
    rate_limit_requests_per_minute: int = Field(default=60, ge=1)
    rate_limit_tokens_per_day: int = Field(default=200_000, ge=1)
    # PII masking: emails, phones, card numbers and Aadhaar-like numbers become
    # placeholders before a prompt reaches a provider, cache or embedding API.
    pii_masking_enabled: bool = True
    # Put the original values back into the response (per request: x-pii-restore header).
    pii_restore_response: bool = True

    @field_validator("database_url")
    @classmethod
    def _async_postgres(cls, value: str) -> str:
        if not value.startswith("postgresql+asyncpg://"):
            raise ValueError("must start with postgresql+asyncpg://")
        return value

    @field_validator("redis_url")
    @classmethod
    def _redis_scheme(cls, value: str) -> str:
        if not value.startswith(("redis://", "rediss://")):
            raise ValueError("must start with redis:// or rediss://")
        return value

    @model_validator(mode="after")
    def _at_least_one_provider(self) -> Self:
        if self.groq_api_key is None and self.gemini_api_key is None:
            raise ValueError("set at least one of GROQ_API_KEY or GEMINI_API_KEY")
        return self


def _format_errors(exc: ValidationError) -> str:
    lines = []
    for error in exc.errors():
        field = ".".join(str(part) for part in error["loc"]).upper()
        if error["type"] == "missing":
            reason = "required but not set"
        else:
            reason = error["msg"].removeprefix("Value error, ")
        lines.append(f"  - {field}: {reason}" if field else f"  - {reason}")
    return (
        "Invalid configuration:\n"
        + "\n".join(lines)
        + "\nSet these environment variables (see .env.example)."
    )


def load_settings(env_file: str | Path | None = ".env") -> Settings:
    try:
        return Settings(_env_file=env_file)  # type: ignore[call-arg]
    except ValidationError as exc:
        raise ConfigError(_format_errors(exc)) from None


@lru_cache
def get_settings() -> Settings:
    return load_settings()

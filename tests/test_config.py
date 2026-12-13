"""Step 1.3: settings load from env and fail fast with a clear message."""

import pytest

from app.config import ConfigError, Settings, load_settings

VALID_ENV = {
    "DATABASE_URL": "postgresql+asyncpg://u:p@localhost:5432/db",
    "REDIS_URL": "redis://localhost:6379/0",
    "ADMIN_TOKEN": "a" * 32,
    "GROQ_API_KEY": "gsk_test",
    "GEMINI_API_KEY": "gem_test",
}


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for name, value in VALID_ENV.items():
        monkeypatch.setenv(name, value)
    return monkeypatch


def test_loads_valid_settings(env: pytest.MonkeyPatch) -> None:
    settings = load_settings(env_file=None)
    assert isinstance(settings, Settings)
    assert settings.admin_token.get_secret_value() == "a" * 32


def test_missing_required_vars_are_named_in_one_message(env: pytest.MonkeyPatch) -> None:
    env.delenv("ADMIN_TOKEN")
    env.delenv("DATABASE_URL")
    with pytest.raises(ConfigError) as excinfo:
        load_settings(env_file=None)
    message = str(excinfo.value)
    assert "ADMIN_TOKEN" in message
    assert "DATABASE_URL" in message
    assert ".env.example" in message


def test_at_least_one_provider_key_is_required(env: pytest.MonkeyPatch) -> None:
    env.delenv("GROQ_API_KEY")
    env.setenv("GEMINI_API_KEY", "")  # blank counts as not set
    with pytest.raises(ConfigError) as excinfo:
        load_settings(env_file=None)
    assert "GROQ_API_KEY" in str(excinfo.value)
    assert "GEMINI_API_KEY" in str(excinfo.value)


def test_one_provider_key_is_enough(env: pytest.MonkeyPatch) -> None:
    env.delenv("GEMINI_API_KEY")
    settings = load_settings(env_file=None)
    assert settings.gemini_api_key is None


def test_database_url_must_use_asyncpg_driver(env: pytest.MonkeyPatch) -> None:
    env.setenv("DATABASE_URL", "postgresql://u:p@localhost/db")
    with pytest.raises(ConfigError, match="DATABASE_URL"):
        load_settings(env_file=None)


def test_admin_token_must_be_long(env: pytest.MonkeyPatch) -> None:
    env.setenv("ADMIN_TOKEN", "short")
    with pytest.raises(ConfigError, match="ADMIN_TOKEN"):
        load_settings(env_file=None)


def test_secrets_are_hidden_in_repr(env: pytest.MonkeyPatch) -> None:
    settings = load_settings(env_file=None)
    text = repr(settings)
    assert "gsk_test" not in text
    assert "a" * 32 not in text


def test_hosted_postgres_url_with_ssl_is_accepted(env: pytest.MonkeyPatch) -> None:
    """Neon and similar hosts need TLS: asyncpg takes it as ?ssl=require."""
    env.setenv("DATABASE_URL", "postgresql+asyncpg://u:p@ep-x.aws.neon.tech/neondb?ssl=require")
    env.setenv("REDIS_URL", "rediss://default:token@eu1-x.upstash.io:6379")
    settings = load_settings(env_file=None)
    assert settings.database_url.endswith("?ssl=require")
    assert settings.redis_url.startswith("rediss://")

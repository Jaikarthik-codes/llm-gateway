"""Shared test fixtures.

Tests run against real Postgres and Redis (local services or CI service containers).
Provider HTTP calls are always mocked with respx, never sent for real.
"""

import os

# Point the app at test-only stores BEFORE app modules are imported.
# Override with TEST_DATABASE_URL / TEST_REDIS_URL (e.g. in CI).
os.environ["DATABASE_URL"] = os.environ.get(
    "TEST_DATABASE_URL", "postgresql+asyncpg://gateway:gateway@localhost:5432/gateway_test"
)
os.environ["REDIS_URL"] = os.environ.get("TEST_REDIS_URL", "redis://localhost:6379/15")
os.environ["ADMIN_TOKEN"] = "test-admin-token-0123456789"
# Fake provider keys: tests never call real providers (respx mocks them).
os.environ["GROQ_API_KEY"] = "test-groq-key"
os.environ["GEMINI_API_KEY"] = "test-gemini-key"
# Off by default so tests of other features need not mock embeddings; semantic-cache
# tests turn it on through their own settings.
os.environ["SEMANTIC_CACHE_ENABLED"] = "false"
os.environ["RETRY_BASE_DELAY_SECONDS"] = "0"  # no real waiting between retries in tests
os.environ["RETRY_MAX_DELAY_SECONDS"] = "1"  # longer Retry-After values skip to the fallback
os.environ["MODELS_CONFIG_PATH"] = os.path.join(
    os.path.dirname(__file__), "fixtures", "models.yaml"
)

import asyncio
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest
from alembic import command as alembic_command
from alembic.config import Config as AlembicConfig
from asgi_lifespan import LifespanManager
from fastapi import FastAPI
from redis.asyncio import Redis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.config import Settings, load_settings
from app.main import create_app

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def settings() -> Settings:
    return load_settings(env_file=None)


@pytest.fixture
def app(settings: Settings) -> FastAPI:
    return create_app(settings)


@pytest.fixture
async def clean_redis() -> AsyncIterator[None]:
    """Empty the test Redis database before a test."""
    redis = Redis.from_url(os.environ["REDIS_URL"])
    await redis.flushdb()
    await redis.aclose()
    yield


@pytest.fixture
async def client(
    app: FastAPI, clean_db: None, clean_redis: None
) -> AsyncIterator[httpx.AsyncClient]:
    async with LifespanManager(app) as manager:
        transport = httpx.ASGITransport(app=manager.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            yield c


# --- Database helpers -------------------------------------------------------------------------
# Alembic's env.py calls asyncio.run(), which cannot run inside pytest's event loop,
# so schema setup runs in a worker thread.


def _in_thread(fn, *args):  # type: ignore[no-untyped-def]
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(fn, *args).result()


def alembic_config() -> AlembicConfig:
    cfg = AlembicConfig(toml_file=str(PROJECT_ROOT / "pyproject.toml"))
    cfg.set_main_option("sqlalchemy.url", os.environ["DATABASE_URL"])
    return cfg


def run_alembic(command_name: str, revision: str) -> None:
    _in_thread(getattr(alembic_command, command_name), alembic_config(), revision)


async def _reset_schema(url: str) -> None:
    engine = create_async_engine(url)
    async with engine.begin() as conn:
        await conn.execute(text("DROP SCHEMA public CASCADE"))
        await conn.execute(text("CREATE SCHEMA public"))
    await engine.dispose()


@pytest.fixture(scope="session")
def migrated_db() -> str:
    """Fresh test schema, migrated to head once per test session."""
    url = os.environ["DATABASE_URL"]
    _in_thread(asyncio.run, _reset_schema(url))
    run_alembic("upgrade", "head")
    return url


@pytest.fixture
async def clean_db(migrated_db: str) -> None:
    """Empty every table before a test, so tests never depend on each other."""
    engine = create_async_engine(migrated_db)
    async with engine.begin() as conn:
        await conn.execute(
            text("TRUNCATE api_keys, requests, cache_entries RESTART IDENTITY CASCADE")
        )
    await engine.dispose()


ADMIN_HEADERS = {"Authorization": f"Bearer {os.environ['ADMIN_TOKEN']}"}


async def create_api_key(client: httpx.AsyncClient, name: str = "test-app") -> dict:
    response = await client.post("/admin/keys", json={"name": name}, headers=ADMIN_HEADERS)
    assert response.status_code == 201, response.text
    return response.json()


async def auth_headers(client: httpx.AsyncClient) -> dict[str, str]:
    """Create a client API key and return the headers that use it."""
    created = await create_api_key(client)
    return {"Authorization": f"Bearer {created['key']}"}

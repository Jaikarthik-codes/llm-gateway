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

from collections.abc import AsyncIterator

import httpx
import pytest
from asgi_lifespan import LifespanManager
from fastapi import FastAPI

from app.config import Settings, load_settings
from app.main import create_app


@pytest.fixture
def settings() -> Settings:
    return load_settings(env_file=None)


@pytest.fixture
def app(settings: Settings) -> FastAPI:
    return create_app(settings)


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    async with LifespanManager(app) as manager:
        transport = httpx.ASGITransport(app=manager.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            yield c

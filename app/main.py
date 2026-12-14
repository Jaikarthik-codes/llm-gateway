"""FastAPI application entry point.

Run with the app factory, so nothing happens at import time:
    uvicorn app.main:create_app --factory
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from app.api import chat, health, keys, stats, usage
from app.api.errors import register_error_handlers
from app.config import Settings, get_settings
from app.db.redis import create_redis
from app.db.session import create_engine, create_session_factory
from app.logging_config import RequestIdMiddleware, configure_logging
from app.providers.embeddings import GeminiEmbedder
from app.providers.registry import build_providers
from app.services.cache import ExactCache
from app.services.circuit_breaker import CircuitBreaker
from app.services.fallback import RetryPolicy
from app.services.ratelimit import RateLimiter
from app.services.request_log import RequestLogMiddleware
from app.services.router import ModelRouter, load_models_config
from app.services.semantic_cache import SemanticCache

logger = logging.getLogger(__name__)

DASHBOARD_DIR = Path(__file__).resolve().parent.parent / "dashboard"


def _semantic_cache(app: FastAPI, settings: Settings) -> SemanticCache:
    enabled = settings.semantic_cache_enabled and settings.gemini_api_key is not None
    if settings.semantic_cache_enabled and not enabled:
        logger.info("semantic cache disabled: GEMINI_API_KEY is needed for embeddings")
    embedder = GeminiEmbedder(
        settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else "",
        app.state.http,
        model=settings.embedding_model,
        base_url=settings.gemini_base_url,
    )
    return SemanticCache(
        app.state.session_factory,
        embedder,
        threshold=settings.semantic_cache_threshold,
        ttl_seconds=settings.cache_ttl_seconds,
        enabled=enabled,
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    app.state.engine = create_engine(settings.database_url)
    app.state.session_factory = create_session_factory(app.state.engine)
    app.state.redis = create_redis(settings.redis_url)
    # One shared HTTP client: pooled connections to providers.
    app.state.http = httpx.AsyncClient(timeout=settings.provider_timeout_seconds)
    providers = build_providers(settings, app.state.http)
    app.state.model_router = ModelRouter(app.state.model_routes, providers)
    app.state.retry_policy = RetryPolicy(
        max_retries=settings.provider_max_retries,
        base_delay=settings.retry_base_delay_seconds,
        max_delay=settings.retry_max_delay_seconds,
    )
    app.state.exact_cache = ExactCache(
        app.state.redis, settings.cache_ttl_seconds, enabled=settings.exact_cache_enabled
    )
    app.state.semantic_cache = _semantic_cache(app, settings)
    app.state.rate_limiter = RateLimiter(app.state.redis)
    app.state.circuit_breaker = CircuitBreaker(
        failure_threshold=settings.circuit_failure_threshold,
        cooldown_seconds=settings.circuit_cooldown_seconds,
    )
    try:
        yield
    finally:
        await app.state.http.aclose()
        await app.state.redis.aclose()
        await app.state.engine.dispose()


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)
    app = FastAPI(
        title="LLM Gateway",
        version="0.1.0",
        description="OpenAI-compatible gateway for Groq and Gemini.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    # Validate the routing file at startup so a bad file fails fast.
    models_config = load_models_config(settings.models_config_path)
    app.state.model_routes = models_config.routes
    app.state.prices = models_config.prices
    for name, route in models_config.routes.items():
        if not models_config.prices.has(route.provider, route.model):
            logger.warning("no price for model; its cost will be unknown", extra={"model": name})
    # Starlette runs the last-added middleware first: RequestId wraps RequestLog.
    app.add_middleware(RequestLogMiddleware)
    app.add_middleware(RequestIdMiddleware)
    register_error_handlers(app)
    app.include_router(health.router)
    app.include_router(keys.router)
    app.include_router(chat.router)
    app.include_router(usage.router)
    app.include_router(stats.router)
    # Static dashboard: the page asks for the admin token and calls /admin/stats.
    app.mount("/dashboard", StaticFiles(directory=DASHBOARD_DIR, html=True), name="dashboard")

    @app.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse("/dashboard/")

    return app

"""Store one `requests` row per authenticated call to the LLM endpoints.

During a request, the auth dependency, the endpoint and the error handlers fill a
CallRecord kept in request.state. RequestLogMiddleware writes it to the database after
the response has been sent, so logging never adds latency or breaks a response.
"""

import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from fastapi import Request
from sqlalchemy.ext.asyncio import async_sessionmaker
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.db.models import RequestLog
from app.logging_config import request_id_var

logger = logging.getLogger(__name__)

STATE_KEY = "call_record"
LOGGED_PATHS = frozenset({"/v1/chat/completions"})
MAX_ERROR_LENGTH = 500


@dataclass
class CallRecord:
    api_key_id: uuid.UUID | None = None
    model: str | None = None
    provider: str | None = None
    upstream_model: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    attempts: int = 0
    fallback_used: bool = False
    cache: str | None = None
    cost_usd: Decimal | None = None
    cost_saved_usd: Decimal | None = None
    error: str | None = None


def call_record(request: Request) -> CallRecord | None:
    """The CallRecord for this request, or None on paths that are not logged."""
    return getattr(request.state, STATE_KEY, None)


def record_error(request: Request, code: str | None, message: str) -> None:
    record = call_record(request)
    if record is not None:
        record.error = f"{code or 'error'}: {message}"[:MAX_ERROR_LENGTH]


@dataclass(frozen=True)
class CallOutcome:
    request_id: str
    status_code: int
    latency_ms: int


Writer = Callable[[async_sessionmaker, CallRecord, CallOutcome], Awaitable[None]]


async def store_call(
    session_factory: async_sessionmaker, record: CallRecord, outcome: CallOutcome
) -> None:
    async with session_factory() as session:
        session.add(
            RequestLog(
                request_id=outcome.request_id,
                api_key_id=record.api_key_id,
                provider=record.provider,
                model=record.model,
                upstream_model=record.upstream_model,
                prompt_tokens=record.prompt_tokens,
                completion_tokens=record.completion_tokens,
                total_tokens=record.prompt_tokens + record.completion_tokens,
                latency_ms=outcome.latency_ms,
                status_code=outcome.status_code,
                attempts=record.attempts,
                fallback_used=record.fallback_used,
                cache=record.cache,
                cost_usd=record.cost_usd,
                cost_saved_usd=record.cost_saved_usd,
                error=record.error,
            )
        )
        await session.commit()


class RequestLogMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"] not in LOGGED_PATHS:
            await self.app(scope, receive, send)
            return

        record = CallRecord()
        scope.setdefault("state", {})[STATE_KEY] = record
        started = time.perf_counter()
        status_code = 500

        async def capture_status(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, capture_status)
        finally:
            if record.api_key_id is not None:  # only authenticated calls are stored
                outcome = CallOutcome(
                    request_id=request_id_var.get() or "",
                    status_code=status_code,
                    latency_ms=round((time.perf_counter() - started) * 1000),
                )
                await self._write(scope["app"], record, outcome)

    @staticmethod
    async def _write(app: Any, record: CallRecord, outcome: CallOutcome) -> None:
        writer: Writer = getattr(app.state, "request_log_writer", store_call)
        try:
            await writer(app.state.session_factory, record, outcome)
        except Exception:
            logger.exception("failed to store request log", extra={"model": record.model})

"""OpenAI-style JSON errors: {"error": {"message", "type", "param", "code"}}.

OpenAI client libraries parse this shape, so every error the gateway returns uses it.
"""

import logging
import math
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.providers.base import (
    ProviderAuthError,
    ProviderBadRequestError,
    ProviderError,
    ProviderRateLimitError,
    ProviderTimeoutError,
)
from app.services.circuit_breaker import CircuitOpenError
from app.services.request_log import record_error

logger = logging.getLogger(__name__)


class GatewayError(Exception):
    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        type: str = "invalid_request_error",
        code: str | None = None,
        param: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.type = type
        self.code = code
        self.param = param
        self.headers = headers


def rate_limited(kind: str, limit: int, retry_after: float) -> GatewayError:
    unit = "requests per minute" if kind == "requests" else "tokens per day"
    return GatewayError(
        429,
        f"Rate limit reached for this API key: {limit} {unit}. Try again later.",
        type="rate_limit_error",
        code="rate_limit_exceeded",
        headers={"Retry-After": str(max(1, math.ceil(retry_after)))},
    )


def from_provider_error(exc: ProviderError) -> GatewayError:
    """Translate a provider failure into the HTTP error the client sees."""
    if isinstance(exc, CircuitOpenError):
        return GatewayError(
            503,
            "The providers for this model are temporarily unavailable. Try again later.",
            type="server_error",
            code="provider_circuit_open",
            headers={"Retry-After": str(max(1, math.ceil(exc.retry_after or 0)))},
        )
    if isinstance(exc, ProviderTimeoutError):
        return GatewayError(
            504,
            f"The {exc.provider} provider timed out.",
            type="server_error",
            code="provider_timeout",
        )
    if isinstance(exc, ProviderRateLimitError):
        headers = (
            {"Retry-After": str(math.ceil(exc.retry_after))}
            if exc.retry_after is not None
            else None
        )
        return GatewayError(
            429,
            f"The {exc.provider} provider is rate limiting requests. Try again later.",
            type="rate_limit_error",
            code="provider_rate_limited",
            headers=headers,
        )
    if isinstance(exc, ProviderAuthError):
        logger.error("provider rejected gateway credentials", extra={"provider": exc.provider})
        return GatewayError(
            502,
            f"The gateway could not authenticate with the {exc.provider} provider.",
            type="server_error",
            code="provider_auth_failed",
        )
    if isinstance(exc, ProviderBadRequestError):
        return GatewayError(
            400,
            f"The {exc.provider} provider rejected the request: {exc.message}",
            code="provider_bad_request",
        )
    return GatewayError(
        502,
        f"The {exc.provider} provider is unavailable.",
        type="server_error",
        code="provider_unavailable",
    )


def error_body(
    message: str, type: str, code: str | None = None, param: str | None = None
) -> dict[str, Any]:
    return {"error": {"message": message, "type": type, "param": param, "code": code}}


async def _gateway_error(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, GatewayError)
    record_error(request, exc.code, exc.message)
    return JSONResponse(
        error_body(exc.message, exc.type, exc.code, exc.param),
        status_code=exc.status_code,
        headers=exc.headers,
    )


def _location(loc: tuple[Any, ...]) -> str:
    # ("body", "messages", 0, "role") -> "messages.0.role"
    parts = [str(p) for p in loc if p not in ("body", "query", "path", "header")]
    return ".".join(parts)


async def _validation_error(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, RequestValidationError)
    errors = exc.errors()
    first = errors[0] if errors else {"loc": (), "msg": "Invalid request"}
    param = _location(tuple(first.get("loc", ())))
    message = f"{param}: {first['msg']}" if param else str(first["msg"])
    if len(errors) > 1:
        message += f" (and {len(errors) - 1} more error(s))"
    record_error(request, "invalid_request", message)
    return JSONResponse(
        error_body(message, "invalid_request_error", "invalid_request", param or None),
        status_code=status.HTTP_400_BAD_REQUEST,
    )


async def _http_exception(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, StarletteHTTPException)
    code = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code)
    return JSONResponse(
        error_body(str(exc.detail), "invalid_request_error", code),
        status_code=exc.status_code,
        headers=getattr(exc, "headers", None),
    )


async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("unhandled error", exc_info=exc)
    record_error(request, "internal_error", type(exc).__name__)
    return JSONResponse(
        error_body("Internal server error", "server_error", "internal_error"),
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
    )


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(GatewayError, _gateway_error)
    app.add_exception_handler(RequestValidationError, _validation_error)
    app.add_exception_handler(StarletteHTTPException, _http_exception)
    app.add_exception_handler(Exception, _unhandled)

"""Provider interface, typed provider errors and shared HTTP helpers.

Every adapter turns an OpenAI-style request into a provider call and returns an
OpenAI-shaped ChatCompletion. Failures become typed errors; `retryable` tells the
fallback logic whether trying again (or another provider) can help.
"""

import logging
from abc import ABC, abstractmethod
from typing import Any, ClassVar, get_args

import httpx

from app.schemas.chat import ChatCompletion, ChatCompletionRequest, FinishReason

logger = logging.getLogger(__name__)

_FINISH_REASONS = set(get_args(FinishReason))


class ProviderError(Exception):
    retryable: ClassVar[bool] = False

    def __init__(
        self,
        provider: str,
        message: str,
        *,
        status_code: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.message = message
        self.status_code = status_code
        self.retry_after = retry_after
        self.attempts = 1  # set by the fallback logic: provider calls made in total


class ProviderTimeoutError(ProviderError):
    retryable = True


class ProviderRateLimitError(ProviderError):
    retryable = True


class ProviderUnavailableError(ProviderError):
    """5xx, connection failure, or a reply we could not understand."""

    retryable = True


class ProviderAuthError(ProviderError):
    """Our provider key was rejected: a gateway configuration problem."""


class ProviderBadRequestError(ProviderError):
    """The provider rejected the request itself (e.g. context too long)."""


class Provider(ABC):
    name: ClassVar[str]

    @abstractmethod
    async def chat(self, request: ChatCompletionRequest, model: str) -> ChatCompletion:
        """Send a non-streaming chat request for `model` (the provider's own model id)."""


def normalize_finish_reason(value: str | None) -> FinishReason | None:
    if value is None:
        return None
    return value if value in _FINISH_REASONS else "stop"  # type: ignore[return-value]


def _seconds(value: str) -> float | None:
    try:
        return max(float(value.removesuffix("s")), 0.0)
    except ValueError:
        return None  # e.g. HTTP-date form; rare for these APIs, so ignored


def _retry_after(response: httpx.Response) -> float | None:
    """`retry-after` header (Groq), else Google's RetryInfo.retryDelay like "17s" (Gemini)."""
    header = response.headers.get("retry-after")
    if header is not None:
        return _seconds(header)
    try:
        details = response.json().get("error", {}).get("details", [])
    except (ValueError, AttributeError):
        return None
    for detail in details if isinstance(details, list) else []:
        if isinstance(detail, dict) and str(detail.get("@type", "")).endswith("RetryInfo"):
            return _seconds(str(detail.get("retryDelay", "")))
    return None


def _upstream_message(response: httpx.Response) -> str:
    try:
        data = response.json()
        message = data.get("error", {}).get("message") if isinstance(data, dict) else None
        if isinstance(message, str) and message:
            return message
    except ValueError:
        pass
    return response.text[:200] or f"HTTP {response.status_code}"


def raise_for_status(provider: str, response: httpx.Response) -> None:
    status = response.status_code
    if status < 400:
        return
    message = _upstream_message(response)
    if status == 429:
        retry_after = _retry_after(response)
        raise ProviderRateLimitError(provider, message, status_code=status, retry_after=retry_after)
    if status in (401, 403):
        raise ProviderAuthError(provider, message, status_code=status)
    if status == 408:
        raise ProviderTimeoutError(provider, message, status_code=status)
    if status >= 500:
        raise ProviderUnavailableError(provider, message, status_code=status)
    raise ProviderBadRequestError(provider, message, status_code=status)


async def post_json(
    http: httpx.AsyncClient,
    provider: str,
    url: str,
    *,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout_seconds: float,
) -> dict[str, Any]:
    """POST JSON and return the decoded body, or raise a typed ProviderError."""
    try:
        response = await http.post(url, json=payload, headers=headers, timeout=timeout_seconds)
    except httpx.TimeoutException as exc:
        raise ProviderTimeoutError(provider, f"timed out after {timeout_seconds}s") from exc
    except httpx.TransportError as exc:
        raise ProviderUnavailableError(
            provider, f"connection failed: {type(exc).__name__}"
        ) from exc

    raise_for_status(provider, response)
    try:
        data = response.json()
    except ValueError as exc:
        raise ProviderUnavailableError(
            provider, "response was not valid JSON", status_code=response.status_code
        ) from exc
    if not isinstance(data, dict):
        raise ProviderUnavailableError(provider, "response JSON was not an object")
    return data

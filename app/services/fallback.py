"""Retry with exponential backoff, then fall back to the next provider.

For each candidate (primary model first, then its fallbacks):
- retryable errors (timeout, 429, 5xx) are retried up to `max_retries` times;
- a 429 whose Retry-After is longer than `max_delay` skips straight to the next candidate;
- auth errors are not retried but do move on to the next candidate;
- bad requests are raised at once: another provider would reject them too.
With a circuit breaker, providers whose circuit is open are skipped without a call.
"""

import asyncio
import logging
import random
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass

from app.providers.base import (
    Provider,
    ProviderAuthError,
    ProviderError,
    ProviderRateLimitError,
    ProviderUnavailableError,
    StreamDelta,
)
from app.schemas.chat import ChatCompletion, ChatCompletionRequest
from app.services.circuit_breaker import CircuitBreaker, CircuitOpenError
from app.services.router import ModelRoute

logger = logging.getLogger(__name__)

Sleep = Callable[[float], Awaitable[None]]
Candidate = tuple[Provider, ModelRoute]


@dataclass(frozen=True)
class RetryPolicy:
    max_retries: int = 2
    base_delay: float = 0.5
    max_delay: float = 4.0

    def backoff(self, retry_number: int) -> float:
        """Exponential backoff with 'equal jitter': between half and all of the step."""
        step = min(self.max_delay, self.base_delay * 2**retry_number)
        return step / 2 + random.uniform(0, step / 2)  # noqa: S311 (not for security)


@dataclass(frozen=True)
class FallbackResult[T]:
    value: T  # what the successful attempt returned
    provider: Provider
    route: ModelRoute
    attempts: int
    fallback_used: bool


@dataclass(frozen=True)
class OpenedStream:
    """A provider stream whose first event has arrived (so it really started)."""

    first: StreamDelta
    rest: AsyncIterator[StreamDelta]


def _delay_before_retry(
    error: ProviderError, retry_number: int, policy: RetryPolicy
) -> float | None:
    """Seconds to wait before retrying this candidate, or None to move on."""
    if not error.retryable or retry_number >= policy.max_retries:
        return None
    if isinstance(error, ProviderRateLimitError) and error.retry_after is not None:
        return error.retry_after if error.retry_after <= policy.max_delay else None
    return policy.backoff(retry_number)


async def call_with_fallback(
    candidates: Sequence[Candidate],
    request: ChatCompletionRequest,
    policy: RetryPolicy,
    *,
    sleep: Sleep = asyncio.sleep,
    breaker: CircuitBreaker | None = None,
) -> FallbackResult[ChatCompletion]:
    """Non-streaming chat call with retries and fallback."""

    async def attempt(provider: Provider, route: ModelRoute) -> ChatCompletion:
        return await provider.chat(request, route.model)

    return await run_with_fallback(candidates, attempt, policy, sleep=sleep, breaker=breaker)


async def open_stream_with_fallback(
    candidates: Sequence[Candidate],
    request: ChatCompletionRequest,
    policy: RetryPolicy,
    *,
    sleep: Sleep = asyncio.sleep,
    breaker: CircuitBreaker | None = None,
) -> FallbackResult[OpenedStream]:
    """Open a stream with retries and fallback. Once the first event has arrived the
    stream is committed: later failures cannot switch provider (text was already sent)."""

    async def attempt(provider: Provider, route: ModelRoute) -> OpenedStream:
        stream = provider.stream(request, route.model)
        try:
            first = await anext(stream)
        except StopAsyncIteration:
            raise ProviderUnavailableError(provider.name, "stream ended without data") from None
        return OpenedStream(first=first, rest=stream)

    return await run_with_fallback(candidates, attempt, policy, sleep=sleep, breaker=breaker)


async def run_with_fallback[T](
    candidates: Sequence[Candidate],
    attempt: Callable[[Provider, ModelRoute], Awaitable[T]],
    policy: RetryPolicy,
    *,
    sleep: Sleep = asyncio.sleep,
    breaker: CircuitBreaker | None = None,
) -> FallbackResult[T]:
    if not candidates:
        raise ValueError("no candidates to call")
    attempts = 0
    last_error: ProviderError | None = None

    for index, (provider, route) in enumerate(candidates):
        retry_number = 0
        while True:
            if breaker is not None and not breaker.allow(provider.name):
                logger.info("circuit open, skipping provider", extra={"provider": provider.name})
                break
            attempts += 1
            try:
                value = await attempt(provider, route)
            except ProviderError as error:
                error.attempts = attempts
                last_error = error
                if breaker is not None and (
                    error.retryable or isinstance(error, ProviderAuthError)
                ):
                    breaker.record_failure(provider.name)
                logger.warning(
                    "provider call failed",
                    extra={
                        "provider": provider.name,
                        "upstream_model": route.model,
                        "error_type": type(error).__name__,
                        "status_code": error.status_code,
                        "attempt": attempts,
                    },
                )
                if not error.retryable and not isinstance(error, ProviderAuthError):
                    raise  # the request itself is bad: no retry, no fallback
                delay = _delay_before_retry(error, retry_number, policy)
                if delay is None:
                    break  # next candidate
                retry_number += 1
                await sleep(delay)
                continue
            if breaker is not None:
                breaker.record_success(provider.name)
            return FallbackResult(
                value=value,
                provider=provider,
                route=route,
                attempts=attempts,
                fallback_used=index > 0,
            )

    if last_error is None:
        # Nothing was called: every candidate's circuit is open.
        assert breaker is not None
        names = [provider.name for provider, _ in candidates]
        error = CircuitOpenError(
            names[0],
            "all providers for this model are cooling down after repeated failures",
            retry_after=min(breaker.retry_after(name) for name in names),
        )
        error.attempts = 0
        raise error
    raise last_error

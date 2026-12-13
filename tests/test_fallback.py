"""Step 2.1: retry with backoff on retryable errors, then switch to the backup provider."""

from collections.abc import Iterable

import pytest

from app.providers.base import (
    Provider,
    ProviderAuthError,
    ProviderBadRequestError,
    ProviderError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from app.schemas.chat import ChatCompletion, ChatCompletionRequest
from app.services.fallback import RetryPolicy, call_with_fallback
from app.services.router import ModelRoute

REQUEST = ChatCompletionRequest.model_validate(
    {"model": "fast", "messages": [{"role": "user", "content": "Hi"}]}
)

Outcome = ChatCompletion | ProviderError


def _ok(text: str) -> ChatCompletion:
    return ChatCompletion.create(
        model="m", content=text, finish_reason="stop", prompt_tokens=1, completion_tokens=1
    )


class ScriptedProvider(Provider):
    """Returns (or raises) the scripted outcomes in order."""

    def __init__(self, name: str, outcomes: Iterable[Outcome]) -> None:
        self.name = name  # type: ignore[misc]
        self.outcomes = list(outcomes)
        self.calls = 0

    async def chat(self, request: ChatCompletionRequest, model: str) -> ChatCompletion:
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, ProviderError):
            raise outcome
        return outcome


def _candidate(provider: ScriptedProvider, model: str) -> tuple[Provider, ModelRoute]:
    return provider, ModelRoute(provider=provider.name, model=model)  # type: ignore[arg-type]


class SleepRecorder:
    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, delay: float) -> None:
        self.delays.append(delay)


POLICY = RetryPolicy(max_retries=2, base_delay=0.5, max_delay=4.0)


def _down(name: str) -> ProviderUnavailableError:
    return ProviderUnavailableError(name, "down", status_code=503)


async def test_first_try_success_does_not_sleep() -> None:
    groq = ScriptedProvider("groq", [_ok("a")])
    sleep = SleepRecorder()
    result = await call_with_fallback([_candidate(groq, "g1")], REQUEST, POLICY, sleep=sleep)
    assert result.completion.choices[0].message.content == "a"
    assert (result.provider.name, result.attempts, result.fallback_used) == ("groq", 1, False)
    assert sleep.delays == []


async def test_retries_retryable_error_with_backoff() -> None:
    groq = ScriptedProvider("groq", [_down("groq"), ProviderTimeoutError("groq", "t"), _ok("a")])
    sleep = SleepRecorder()
    result = await call_with_fallback([_candidate(groq, "g1")], REQUEST, POLICY, sleep=sleep)
    assert result.attempts == 3
    assert groq.calls == 3
    # exponential backoff with jitter: attempt n waits between half and all of base * 2**n
    assert 0.25 <= sleep.delays[0] <= 0.5
    assert 0.5 <= sleep.delays[1] <= 1.0


async def test_switches_to_backup_after_retries_are_used_up() -> None:
    groq = ScriptedProvider("groq", [_down("groq")] * 3)
    gemini = ScriptedProvider("gemini", [_ok("from backup")])
    result = await call_with_fallback(
        [_candidate(groq, "g1"), _candidate(gemini, "m1")], REQUEST, POLICY, sleep=SleepRecorder()
    )
    assert result.completion.choices[0].message.content == "from backup"
    assert (result.provider.name, result.route.model) == ("gemini", "m1")
    assert result.attempts == 4
    assert result.fallback_used is True
    assert groq.calls == 3


async def test_rate_limit_waits_for_short_retry_after() -> None:
    groq = ScriptedProvider(
        "groq", [ProviderRateLimitError("groq", "slow down", retry_after=1.5), _ok("a")]
    )
    sleep = SleepRecorder()
    await call_with_fallback([_candidate(groq, "g1")], REQUEST, POLICY, sleep=sleep)
    assert sleep.delays == [1.5]


async def test_rate_limit_with_long_retry_after_switches_immediately() -> None:
    groq = ScriptedProvider("groq", [ProviderRateLimitError("groq", "wait", retry_after=17)])
    gemini = ScriptedProvider("gemini", [_ok("b")])
    sleep = SleepRecorder()
    result = await call_with_fallback(
        [_candidate(groq, "g1"), _candidate(gemini, "m1")], REQUEST, POLICY, sleep=sleep
    )
    assert result.provider.name == "gemini"
    assert groq.calls == 1
    assert sleep.delays == []


async def test_auth_error_is_not_retried_but_falls_back() -> None:
    groq = ScriptedProvider("groq", [ProviderAuthError("groq", "bad key")])
    gemini = ScriptedProvider("gemini", [_ok("b")])
    result = await call_with_fallback(
        [_candidate(groq, "g1"), _candidate(gemini, "m1")], REQUEST, POLICY, sleep=SleepRecorder()
    )
    assert groq.calls == 1
    assert result.provider.name == "gemini"


async def test_bad_request_is_raised_without_retry_or_fallback() -> None:
    groq = ScriptedProvider("groq", [ProviderBadRequestError("groq", "context too long")])
    gemini = ScriptedProvider("gemini", [_ok("b")])
    with pytest.raises(ProviderBadRequestError):
        await call_with_fallback(
            [_candidate(groq, "g1"), _candidate(gemini, "m1")],
            REQUEST,
            POLICY,
            sleep=SleepRecorder(),
        )
    assert (groq.calls, gemini.calls) == (1, 0)


async def test_when_everything_fails_the_last_error_is_raised() -> None:
    groq = ScriptedProvider("groq", [_down("groq")] * 3)
    gemini = ScriptedProvider("gemini", [ProviderRateLimitError("gemini", "x", retry_after=60)])
    with pytest.raises(ProviderRateLimitError) as excinfo:
        await call_with_fallback(
            [_candidate(groq, "g1"), _candidate(gemini, "m1")],
            REQUEST,
            POLICY,
            sleep=SleepRecorder(),
        )
    assert excinfo.value.provider == "gemini"
    assert excinfo.value.attempts == 4


async def test_backoff_is_capped() -> None:
    policy = RetryPolicy(max_retries=5, base_delay=1.0, max_delay=2.0)
    groq = ScriptedProvider("groq", [_down("groq")] * 5 + [_ok("a")])
    sleep = SleepRecorder()
    await call_with_fallback([_candidate(groq, "g1")], REQUEST, policy, sleep=sleep)
    assert max(sleep.delays) <= 2.0


async def test_zero_retries_means_one_attempt_per_candidate() -> None:
    policy = RetryPolicy(max_retries=0, base_delay=0.5, max_delay=4.0)
    groq = ScriptedProvider("groq", [_down("groq")])
    gemini = ScriptedProvider("gemini", [_ok("b")])
    result = await call_with_fallback(
        [_candidate(groq, "g1"), _candidate(gemini, "m1")], REQUEST, policy, sleep=SleepRecorder()
    )
    assert result.attempts == 2

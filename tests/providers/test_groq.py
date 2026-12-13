"""Step 1.7: Groq adapter maps OpenAI-style requests/responses and typed errors (respx mocks)."""

import json

import httpx
import pytest
import respx

from app.providers.base import (
    ProviderAuthError,
    ProviderBadRequestError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from app.providers.groq import GroqProvider
from app.schemas.chat import ChatCompletionRequest

URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL = "openai/gpt-oss-20b"

GROQ_OK = {
    "id": "chatcmpl-groq-1",
    "object": "chat.completion",
    "created": 1765000000,
    "model": MODEL,
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from Groq"},
            "finish_reason": "stop",
            "logprobs": None,
        }
    ],
    "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16},
}


def _request(**overrides: object) -> ChatCompletionRequest:
    payload: dict[str, object] = {
        "model": "fast",
        "messages": [
            {"role": "developer", "content": "Be brief."},
            {"role": "user", "content": "Hi", "name": "alice"},
        ],
    }
    payload.update(overrides)
    return ChatCompletionRequest.model_validate(payload)


@pytest.fixture
async def groq():  # type: ignore[no-untyped-def]
    async with httpx.AsyncClient() as http:
        yield GroqProvider(api_key="gsk-test", http=http, timeout=5.0)


async def test_success_is_mapped_to_openai_shape(
    groq: GroqProvider, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(URL).mock(return_value=httpx.Response(200, json=GROQ_OK))
    completion = await groq.chat(_request(), model=MODEL)
    assert completion.object == "chat.completion"
    assert completion.model == MODEL
    assert completion.choices[0].message.content == "Hello from Groq"
    assert completion.choices[0].finish_reason == "stop"
    assert completion.usage is not None
    assert (completion.usage.prompt_tokens, completion.usage.completion_tokens) == (12, 4)
    assert completion.usage.total_tokens == 16


async def test_request_payload_and_auth(groq: GroqProvider, respx_mock: respx.MockRouter) -> None:
    route = respx_mock.post(URL).mock(return_value=httpx.Response(200, json=GROQ_OK))
    await groq.chat(
        _request(temperature=0.2, max_tokens=64, stop="END", top_p=0.9, stream=True), model=MODEL
    )
    sent = route.calls.last.request
    assert sent.headers["authorization"] == "Bearer gsk-test"
    body = json.loads(sent.content)
    assert body == {
        "model": MODEL,
        # Groq rejects messages[].name, and 'developer' is sent as 'system'.
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hi"},
        ],
        "temperature": 0.2,
        "top_p": 0.9,
        "max_completion_tokens": 64,
        "stop": ["END"],
        "stream": False,
    }


async def test_unset_options_are_not_sent(groq: GroqProvider, respx_mock: respx.MockRouter) -> None:
    route = respx_mock.post(URL).mock(return_value=httpx.Response(200, json=GROQ_OK))
    await groq.chat(_request(), model=MODEL)
    body = json.loads(route.calls.last.request.content)
    assert set(body) == {"model", "messages", "stream"}


async def test_unknown_finish_reason_becomes_stop(
    groq: GroqProvider, respx_mock: respx.MockRouter
) -> None:
    data = json.loads(json.dumps(GROQ_OK))
    data["choices"][0]["finish_reason"] = "something_new"
    respx_mock.post(URL).mock(return_value=httpx.Response(200, json=data))
    completion = await groq.chat(_request(), model=MODEL)
    assert completion.choices[0].finish_reason == "stop"


async def test_429_is_rate_limit_with_retry_after(
    groq: GroqProvider, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(URL).mock(
        return_value=httpx.Response(
            429, headers={"retry-after": "2"}, json={"error": {"message": "Rate limit reached"}}
        )
    )
    with pytest.raises(ProviderRateLimitError) as excinfo:
        await groq.chat(_request(), model=MODEL)
    assert excinfo.value.retryable
    assert excinfo.value.retry_after == 2.0
    assert excinfo.value.provider == "groq"


@pytest.mark.parametrize("status", [500, 502, 503])
async def test_5xx_is_unavailable(
    groq: GroqProvider, respx_mock: respx.MockRouter, status: int
) -> None:
    respx_mock.post(URL).mock(return_value=httpx.Response(status, text="upstream broke"))
    with pytest.raises(ProviderUnavailableError) as excinfo:
        await groq.chat(_request(), model=MODEL)
    assert excinfo.value.retryable
    assert excinfo.value.status_code == status


async def test_timeout_is_typed(groq: GroqProvider, respx_mock: respx.MockRouter) -> None:
    respx_mock.post(URL).mock(side_effect=httpx.ReadTimeout("slow"))
    with pytest.raises(ProviderTimeoutError) as excinfo:
        await groq.chat(_request(), model=MODEL)
    assert excinfo.value.retryable


async def test_connection_error_is_unavailable(
    groq: GroqProvider, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(URL).mock(side_effect=httpx.ConnectError("refused"))
    with pytest.raises(ProviderUnavailableError):
        await groq.chat(_request(), model=MODEL)


@pytest.mark.parametrize("status", [401, 403])
async def test_auth_failure_is_not_retryable(
    groq: GroqProvider, respx_mock: respx.MockRouter, status: int
) -> None:
    respx_mock.post(URL).mock(
        return_value=httpx.Response(status, json={"error": {"message": "Invalid API Key"}})
    )
    with pytest.raises(ProviderAuthError) as excinfo:
        await groq.chat(_request(), model=MODEL)
    assert not excinfo.value.retryable


async def test_400_keeps_upstream_message(groq: GroqProvider, respx_mock: respx.MockRouter) -> None:
    respx_mock.post(URL).mock(
        return_value=httpx.Response(
            400, json={"error": {"message": "context too long", "type": "invalid_request_error"}}
        )
    )
    with pytest.raises(ProviderBadRequestError, match="context too long") as excinfo:
        await groq.chat(_request(), model=MODEL)
    assert not excinfo.value.retryable


@pytest.mark.parametrize("body", ["not json", '{"choices": []}', '{"unexpected": true}'])
async def test_garbled_success_body_is_unavailable(
    groq: GroqProvider, respx_mock: respx.MockRouter, body: str
) -> None:
    respx_mock.post(URL).mock(return_value=httpx.Response(200, text=body))
    with pytest.raises(ProviderUnavailableError):
        await groq.chat(_request(), model=MODEL)

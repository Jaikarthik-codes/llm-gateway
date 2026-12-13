"""Step 1.8: Gemini adapter maps OpenAI-style requests to generateContent and back (respx)."""

import copy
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
from app.providers.gemini import GeminiProvider
from app.schemas.chat import ChatCompletionRequest

MODEL = "gemini-4-hydrogen"
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"

GEMINI_OK = {
    "candidates": [
        {
            "content": {"role": "model", "parts": [{"text": "Hello "}, {"text": "from Gemini"}]},
            "finishReason": "STOP",
            "index": 0,
        }
    ],
    "usageMetadata": {
        "promptTokenCount": 9,
        "candidatesTokenCount": 4,
        "thoughtsTokenCount": 6,
        "totalTokenCount": 19,
    },
    "modelVersion": MODEL,
    "responseId": "abc",
}


def _request(messages: list[dict] | None = None, **overrides: object) -> ChatCompletionRequest:
    payload: dict[str, object] = {
        "model": "smart",
        "messages": messages or [{"role": "user", "content": "Hi"}],
    }
    payload.update(overrides)
    return ChatCompletionRequest.model_validate(payload)


@pytest.fixture
async def gemini():  # type: ignore[no-untyped-def]
    async with httpx.AsyncClient() as http:
        yield GeminiProvider(api_key="gem-test", http=http, timeout=5.0)


def _ok(route: respx.Route, body: dict | None = None) -> respx.Route:
    return route.mock(return_value=httpx.Response(200, json=body or GEMINI_OK))


async def test_success_is_mapped_to_openai_shape(
    gemini: GeminiProvider, respx_mock: respx.MockRouter
) -> None:
    _ok(respx_mock.post(URL))
    completion = await gemini.chat(_request(), model=MODEL)
    assert completion.object == "chat.completion"
    assert completion.model == MODEL
    assert completion.choices[0].message.content == "Hello from Gemini"
    assert completion.choices[0].finish_reason == "stop"
    assert completion.usage is not None
    # thinking tokens are billed as output, so they count as completion tokens
    assert completion.usage.prompt_tokens == 9
    assert completion.usage.completion_tokens == 10
    assert completion.usage.total_tokens == 19


async def test_request_mapping(gemini: GeminiProvider, respx_mock: respx.MockRouter) -> None:
    route = _ok(respx_mock.post(URL))
    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "developer", "content": "Answer in English."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
        {"role": "user", "content": "How are you?"},
        {"role": "user", "content": "Also, what time is it?"},
    ]
    await gemini.chat(
        _request(messages, temperature=0.3, top_p=0.8, max_completion_tokens=100, stop=["X"]),
        model=MODEL,
    )
    sent = route.calls.last.request
    assert sent.headers["x-goog-api-key"] == "gem-test"
    assert "key=" not in str(sent.url)  # key never in the URL (it would end up in logs)
    assert json.loads(sent.content) == {
        "systemInstruction": {"parts": [{"text": "Be brief."}, {"text": "Answer in English."}]},
        "contents": [
            {"role": "user", "parts": [{"text": "Hi"}]},
            {"role": "model", "parts": [{"text": "Hello!"}]},
            {
                "role": "user",
                "parts": [{"text": "How are you?"}, {"text": "Also, what time is it?"}],
            },
        ],
        "generationConfig": {
            "temperature": 0.3,
            "topP": 0.8,
            "maxOutputTokens": 100,
            "stopSequences": ["X"],
        },
    }


async def test_minimal_request_has_no_optional_sections(
    gemini: GeminiProvider, respx_mock: respx.MockRouter
) -> None:
    route = _ok(respx_mock.post(URL))
    await gemini.chat(_request(), model=MODEL)
    assert json.loads(route.calls.last.request.content) == {
        "contents": [{"role": "user", "parts": [{"text": "Hi"}]}]
    }


@pytest.mark.parametrize(
    ("gemini_reason", "openai_reason"),
    [
        ("STOP", "stop"),
        ("MAX_TOKENS", "length"),
        ("SAFETY", "content_filter"),
        ("RECITATION", "content_filter"),
        ("PROHIBITED_CONTENT", "content_filter"),
        ("SOMETHING_NEW", "stop"),
    ],
)
async def test_finish_reason_mapping(
    gemini: GeminiProvider, respx_mock: respx.MockRouter, gemini_reason: str, openai_reason: str
) -> None:
    body = copy.deepcopy(GEMINI_OK)
    body["candidates"][0]["finishReason"] = gemini_reason
    _ok(respx_mock.post(URL), body)
    completion = await gemini.chat(_request(), model=MODEL)
    assert completion.choices[0].finish_reason == openai_reason


async def test_thought_parts_are_not_returned(
    gemini: GeminiProvider, respx_mock: respx.MockRouter
) -> None:
    body = copy.deepcopy(GEMINI_OK)
    body["candidates"][0]["content"]["parts"] = [
        {"text": "thinking...", "thought": True},
        {"text": "Answer"},
    ]
    _ok(respx_mock.post(URL), body)
    completion = await gemini.chat(_request(), model=MODEL)
    assert completion.choices[0].message.content == "Answer"


async def test_blocked_prompt_returns_content_filter(
    gemini: GeminiProvider, respx_mock: respx.MockRouter
) -> None:
    body = {
        "promptFeedback": {"blockReason": "SAFETY"},
        "usageMetadata": {"promptTokenCount": 7, "totalTokenCount": 7},
    }
    _ok(respx_mock.post(URL), body)
    completion = await gemini.chat(_request(), model=MODEL)
    assert completion.choices[0].finish_reason == "content_filter"
    assert completion.choices[0].message.content == ""
    assert completion.usage is not None
    assert completion.usage.prompt_tokens == 7


async def test_429_reads_retry_delay_from_error_details(
    gemini: GeminiProvider, respx_mock: respx.MockRouter
) -> None:
    error = {
        "error": {
            "code": 429,
            "message": "Resource has been exhausted",
            "status": "RESOURCE_EXHAUSTED",
            "details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "17s"}],
        }
    }
    respx_mock.post(URL).mock(return_value=httpx.Response(429, json=error))
    with pytest.raises(ProviderRateLimitError) as excinfo:
        await gemini.chat(_request(), model=MODEL)
    assert excinfo.value.retry_after == 17.0
    assert excinfo.value.provider == "gemini"


async def test_invalid_api_key_400_is_auth_error(
    gemini: GeminiProvider, respx_mock: respx.MockRouter
) -> None:
    error = {
        "error": {
            "code": 400,
            "message": "API key not valid. Please pass a valid API key.",
            "status": "INVALID_ARGUMENT",
            "details": [
                {"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "API_KEY_INVALID"}
            ],
        }
    }
    respx_mock.post(URL).mock(return_value=httpx.Response(400, json=error))
    with pytest.raises(ProviderAuthError):
        await gemini.chat(_request(), model=MODEL)


async def test_other_400_is_bad_request(
    gemini: GeminiProvider, respx_mock: respx.MockRouter
) -> None:
    error = {"error": {"code": 400, "message": "Invalid temperature", "status": "INVALID_ARGUMENT"}}
    respx_mock.post(URL).mock(return_value=httpx.Response(400, json=error))
    with pytest.raises(ProviderBadRequestError, match="Invalid temperature"):
        await gemini.chat(_request(), model=MODEL)


async def test_503_is_unavailable(gemini: GeminiProvider, respx_mock: respx.MockRouter) -> None:
    respx_mock.post(URL).mock(return_value=httpx.Response(503, json={"error": {"message": "x"}}))
    with pytest.raises(ProviderUnavailableError):
        await gemini.chat(_request(), model=MODEL)


async def test_timeout_is_typed(gemini: GeminiProvider, respx_mock: respx.MockRouter) -> None:
    respx_mock.post(URL).mock(side_effect=httpx.ConnectTimeout("slow"))
    with pytest.raises(ProviderTimeoutError):
        await gemini.chat(_request(), model=MODEL)


async def test_garbled_body_is_unavailable(
    gemini: GeminiProvider, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(URL).mock(return_value=httpx.Response(200, json={"candidates": "nope"}))
    with pytest.raises(ProviderUnavailableError):
        await gemini.chat(_request(), model=MODEL)

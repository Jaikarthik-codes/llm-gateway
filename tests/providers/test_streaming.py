"""Step 3.1: provider streaming, normalised to StreamDelta events (respx mocks)."""

import json

import httpx
import pytest
import respx

from app.providers.base import (
    ProviderRateLimitError,
    ProviderUnavailableError,
    StreamDelta,
)
from app.providers.gemini import GeminiProvider
from app.providers.groq import GroqProvider
from app.schemas.chat import ChatCompletionRequest, Usage
from tests.providers.sse import sse_response

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_STREAM_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/gemini-4-hydrogen"
    ":streamGenerateContent"
)
REQUEST = ChatCompletionRequest.model_validate(
    {"model": "fast", "stream": True, "messages": [{"role": "user", "content": "Hi"}]}
)


async def _collect(stream) -> list[StreamDelta]:  # type: ignore[no-untyped-def]
    return [delta async for delta in stream]


def _groq_chunk(content: str | None = None, finish: str | None = None, **extra: object) -> dict:
    delta = {} if content is None else {"content": content}
    return {
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        **extra,
    }


@pytest.fixture
async def http():  # type: ignore[no-untyped-def]
    async with httpx.AsyncClient() as client:
        yield client


# --- Groq ---


async def test_groq_stream_yields_text_finish_and_usage(
    http: httpx.AsyncClient, respx_mock: respx.MockRouter
) -> None:
    route = respx_mock.post(GROQ_URL).mock(
        return_value=sse_response(
            {"choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]},
            _groq_chunk("Hel"),
            _groq_chunk("lo"),
            _groq_chunk(finish="stop"),
            {"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 2}},
            "[DONE]",
        )
    )
    deltas = await _collect(GroqProvider("k", http).stream(REQUEST, "openai/gpt-oss-20b"))

    body = json.loads(route.calls.last.request.content)
    assert body["stream"] is True
    assert body["stream_options"] == {"include_usage": True}
    assert "".join(d.content for d in deltas) == "Hello"
    assert [d.finish_reason for d in deltas if d.finish_reason] == ["stop"]
    assert [d.usage for d in deltas if d.usage] == [
        Usage(prompt_tokens=4, completion_tokens=2, total_tokens=6)
    ]


async def test_groq_usage_in_x_groq_is_understood(
    http: httpx.AsyncClient, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(GROQ_URL).mock(
        return_value=sse_response(
            _groq_chunk("ok"),
            _groq_chunk(
                finish="stop", x_groq={"usage": {"prompt_tokens": 7, "completion_tokens": 1}}
            ),
            "[DONE]",
        )
    )
    deltas = await _collect(GroqProvider("k", http).stream(REQUEST, "m"))
    assert [d.usage.total_tokens for d in deltas if d.usage] == [8]


async def test_groq_stream_error_is_raised_when_opening(
    http: httpx.AsyncClient, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(GROQ_URL).mock(
        return_value=httpx.Response(429, headers={"retry-after": "2"}, json={"error": {}})
    )
    stream = GroqProvider("k", http).stream(REQUEST, "m")
    with pytest.raises(ProviderRateLimitError) as excinfo:
        await anext(stream)
    assert excinfo.value.retry_after == 2


async def test_bad_json_in_stream_is_unavailable(
    http: httpx.AsyncClient, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(GROQ_URL).mock(return_value=sse_response(_groq_chunk("a"), "{broken"))
    with pytest.raises(ProviderUnavailableError):
        await _collect(GroqProvider("k", http).stream(REQUEST, "m"))


# --- Gemini ---


def _gemini_chunk(text: str, finish: str | None = None, usage: dict | None = None) -> dict:
    candidate: dict = {"content": {"role": "model", "parts": [{"text": text}]}}
    if finish:
        candidate["finishReason"] = finish
    chunk: dict = {"candidates": [candidate]}
    if usage:
        chunk["usageMetadata"] = usage
    return chunk


async def test_gemini_stream_uses_sse_endpoint_and_maps_chunks(
    http: httpx.AsyncClient, respx_mock: respx.MockRouter
) -> None:
    route = respx_mock.post(GEMINI_STREAM_URL).mock(
        return_value=sse_response(
            _gemini_chunk("Hel", usage={"promptTokenCount": 5}),
            {"candidates": [{"content": {"parts": [{"text": "hmm", "thought": True}]}}]},
            _gemini_chunk(
                "lo",
                finish="MAX_TOKENS",
                usage={"promptTokenCount": 5, "candidatesTokenCount": 2, "thoughtsTokenCount": 3},
            ),
        )
    )
    deltas = await _collect(GeminiProvider("g", http).stream(REQUEST, "gemini-4-hydrogen"))

    sent = route.calls.last.request
    assert sent.url.params["alt"] == "sse"
    assert sent.headers["x-goog-api-key"] == "g"
    assert "".join(d.content for d in deltas) == "Hello"
    assert [d.finish_reason for d in deltas if d.finish_reason] == ["length"]
    # usage is cumulative in Gemini chunks: only the final numbers count
    assert [d.usage for d in deltas if d.usage][-1] == Usage(
        prompt_tokens=5, completion_tokens=5, total_tokens=10
    )


async def test_gemini_stream_error_is_raised_when_opening(
    http: httpx.AsyncClient, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(GEMINI_STREAM_URL).mock(return_value=httpx.Response(503, text="busy"))
    with pytest.raises(ProviderUnavailableError):
        await anext(GeminiProvider("g", http).stream(REQUEST, "gemini-4-hydrogen"))

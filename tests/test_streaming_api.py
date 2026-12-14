"""Step 3.1 end to end: stream=true returns OpenAI-style server-sent events."""

import json
from decimal import Decimal

import httpx
import respx
from fastapi import FastAPI
from sqlalchemy import select

from app.db.models import RequestLog
from tests.conftest import auth_headers
from tests.providers.sse import sse_response

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_STREAM_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/gemini-4-hydrogen"
    ":streamGenerateContent"
)


def _chunk(content: str | None = None, finish: str | None = None) -> dict:
    delta = {} if content is None else {"content": content}
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


USAGE = {"choices": [], "usage": {"prompt_tokens": 300_000, "completion_tokens": 50_000}}


def _groq_stream(*texts: str) -> httpx.Response:
    return sse_response(*[_chunk(t) for t in texts], _chunk(finish="stop"), USAGE, "[DONE]")


def _events(response: httpx.Response) -> list[dict | str]:
    events: list[dict | str] = []
    for block in response.text.split("\n\n"):
        if block.startswith("data: "):
            data = block.removeprefix("data: ")
            events.append(data if data == "[DONE]" else json.loads(data))
    return events


def _text(events: list[dict | str]) -> str:
    return "".join(
        e["choices"][0]["delta"].get("content", "")
        for e in events
        if isinstance(e, dict) and e.get("choices")
    )


def _ask(text: str = "Hi", model: str = "fast", **extra: object) -> dict[str, object]:
    return {
        "model": model,
        "stream": True,
        "messages": [{"role": "user", "content": text}],
        **extra,
    }


async def test_stream_is_openai_shaped_sse(
    client: httpx.AsyncClient, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(GROQ_URL).mock(return_value=_groq_stream("Hel", "lo"))
    headers = await auth_headers(client)
    response = await client.post("/v1/chat/completions", json=_ask(), headers=headers)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["x-gateway-provider"] == "groq"
    assert response.headers["x-cache"] == "miss"
    assert "x-ratelimit-remaining-requests" in response.headers
    events = _events(response)
    assert events[-1] == "[DONE]"
    chunks = [e for e in events if isinstance(e, dict)]
    assert all(c["object"] == "chat.completion.chunk" for c in chunks)
    assert all(c["model"] == "fast" for c in chunks)
    assert len({c["id"] for c in chunks}) == 1
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    assert _text(events) == "Hello"
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    assert "usage" not in chunks[-1] or chunks[-1]["usage"] is None


async def test_include_usage_adds_a_usage_chunk(
    client: httpx.AsyncClient, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(GROQ_URL).mock(return_value=_groq_stream("ok"))
    headers = await auth_headers(client)
    response = await client.post(
        "/v1/chat/completions",
        json=_ask(stream_options={"include_usage": True}),
        headers=headers,
    )
    last_chunk = [e for e in _events(response) if isinstance(e, dict)][-1]
    assert last_chunk["choices"] == []
    assert last_chunk["usage"] == {
        "prompt_tokens": 300_000,
        "completion_tokens": 50_000,
        "total_tokens": 350_000,
    }


async def test_stream_is_logged_and_priced_after_it_ends(
    client: httpx.AsyncClient, app: FastAPI, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(GROQ_URL).mock(return_value=_groq_stream("a", "b"))
    headers = await auth_headers(client)
    await client.post("/v1/chat/completions", json=_ask(), headers=headers)
    async with app.state.session_factory() as session:
        [row] = (await session.scalars(select(RequestLog))).all()
    assert (row.status_code, row.provider, row.total_tokens) == (200, "groq", 350_000)
    assert row.cost_usd == Decimal("0.4")  # fixture prices: 0.3 * $1 + 0.05 * $2
    assert row.error is None


async def test_streamed_answer_is_cached_for_both_modes(
    client: httpx.AsyncClient, respx_mock: respx.MockRouter
) -> None:
    route = respx_mock.post(GROQ_URL).mock(return_value=_groq_stream("cached ", "text"))
    headers = await auth_headers(client)
    await client.post("/v1/chat/completions", json=_ask(), headers=headers)

    replay = await client.post("/v1/chat/completions", json=_ask(), headers=headers)
    assert replay.headers["x-cache"] == "exact"
    assert _text(_events(replay)) == "cached text"
    assert _events(replay)[-1] == "[DONE]"

    plain = await client.post(
        "/v1/chat/completions", json={**_ask(), "stream": False}, headers=headers
    )
    assert plain.headers["x-cache"] == "exact"
    assert plain.json()["choices"][0]["message"]["content"] == "cached text"
    assert route.call_count == 1


async def test_stream_falls_back_before_the_first_byte(
    client: httpx.AsyncClient, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(GROQ_URL).mock(return_value=httpx.Response(503, text="down"))
    respx_mock.post(GEMINI_STREAM_URL).mock(
        return_value=sse_response(
            {"candidates": [{"content": {"parts": [{"text": "from gemini"}]}}]},
            {
                "candidates": [{"content": {"parts": [{"text": "!"}]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 2, "candidatesTokenCount": 3},
            },
        )
    )
    headers = await auth_headers(client)
    response = await client.post(
        "/v1/chat/completions", json=_ask(model="fast-ha"), headers=headers
    )
    assert response.headers["x-gateway-provider"] == "gemini"
    assert response.headers["x-gateway-fallback"] == "true"
    assert _text(_events(response)) == "from gemini!"


async def test_failure_before_streaming_is_a_normal_json_error(
    client: httpx.AsyncClient, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(GROQ_URL).mock(return_value=httpx.Response(503, text="down"))
    headers = await auth_headers(client)
    response = await client.post("/v1/chat/completions", json=_ask(), headers=headers)
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "provider_unavailable"


async def test_pii_placeholder_split_across_chunks_is_restored(
    client: httpx.AsyncClient, respx_mock: respx.MockRouter
) -> None:
    route = respx_mock.post(GROQ_URL).mock(return_value=_groq_stream("Hi [EMA", "IL_1], ok"))
    headers = await auth_headers(client)
    response = await client.post(
        "/v1/chat/completions", json=_ask("I am ravi@example.com"), headers=headers
    )
    assert b"ravi@example.com" not in route.calls.last.request.content
    assert _text(_events(response)) == "Hi ravi@example.com, ok"


async def test_mid_stream_failure_sends_an_error_event(
    client: httpx.AsyncClient, app: FastAPI, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(GROQ_URL).mock(return_value=sse_response(_chunk("partial"), "{broken"))
    headers = await auth_headers(client)
    response = await client.post("/v1/chat/completions", json=_ask(), headers=headers)

    events = _events(response)
    assert _text(events) == "partial"
    assert events[-1]["error"]["code"] == "provider_unavailable"  # type: ignore[index]
    async with app.state.session_factory() as session:
        [row] = (await session.scalars(select(RequestLog))).all()
    assert row.error is not None
    assert row.error.startswith("stream_interrupted")


async def test_failed_stream_is_not_cached(
    client: httpx.AsyncClient, respx_mock: respx.MockRouter
) -> None:
    route = respx_mock.post(GROQ_URL)
    route.side_effect = [sse_response(_chunk("partial"), "{broken"), _groq_stream("full")]
    headers = await auth_headers(client)
    await client.post("/v1/chat/completions", json=_ask(), headers=headers)
    again = await client.post("/v1/chat/completions", json=_ask(), headers=headers)
    assert again.headers["x-cache"] == "miss"
    assert _text(_events(again)) == "full"

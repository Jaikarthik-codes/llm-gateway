"""Step 2.3 end to end: identical requests are served from the exact cache."""

import httpx
import pytest
import respx
from fastapi import FastAPI
from sqlalchemy import select

from app.db.models import RequestLog
from tests.conftest import auth_headers

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_OK = {
    "choices": [{"message": {"content": "cached answer"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 7, "completion_tokens": 3},
}
BODY = {"model": "fast", "messages": [{"role": "user", "content": "What is a cache?"}]}


@pytest.fixture
def groq(respx_mock: respx.MockRouter) -> respx.Route:
    return respx_mock.post(GROQ_URL).mock(return_value=httpx.Response(200, json=GROQ_OK))


async def _post(client: httpx.AsyncClient, headers: dict[str, str]) -> httpx.Response:
    return await client.post("/v1/chat/completions", json=BODY, headers=headers)


async def test_second_identical_request_is_a_cache_hit(
    client: httpx.AsyncClient, groq: respx.Route
) -> None:
    headers = await auth_headers(client)
    first = await _post(client, headers)
    second = await _post(client, headers)

    assert first.headers["x-cache"] == "miss"
    assert second.status_code == 200
    assert second.headers["x-cache"] == "exact"
    assert groq.call_count == 1
    assert second.json()["choices"] == first.json()["choices"]
    assert second.json()["model"] == "fast"
    assert second.json()["id"] != first.json()["id"]
    assert "x-gateway-provider" not in second.headers


async def test_cache_is_scoped_per_api_key(client: httpx.AsyncClient, groq: respx.Route) -> None:
    await _post(client, await auth_headers(client))
    other = await _post(client, await auth_headers(client))
    assert other.headers["x-cache"] == "miss"
    assert groq.call_count == 2


async def test_no_cache_skips_lookup_but_refreshes_entry(
    client: httpx.AsyncClient, groq: respx.Route
) -> None:
    headers = await auth_headers(client)
    await _post(client, headers)
    bypass = await _post(client, {**headers, "Cache-Control": "no-cache"})
    assert bypass.headers["x-cache"] == "bypass"
    assert groq.call_count == 2
    assert (await _post(client, headers)).headers["x-cache"] == "exact"


async def test_no_store_neither_reads_nor_writes(
    client: httpx.AsyncClient, groq: respx.Route
) -> None:
    headers = await auth_headers(client)
    await _post(client, {**headers, "Cache-Control": "no-store"})
    after = await _post(client, headers)
    assert after.headers["x-cache"] == "miss"
    assert groq.call_count == 2


async def test_failed_calls_are_not_cached(
    client: httpx.AsyncClient, respx_mock: respx.MockRouter
) -> None:
    route = respx_mock.post(GROQ_URL)
    route.side_effect = [
        httpx.Response(400, json={"error": {"message": "nope"}}),
        httpx.Response(200, json=GROQ_OK),
    ]
    headers = await auth_headers(client)
    assert (await _post(client, headers)).status_code == 400
    assert (await _post(client, headers)).headers["x-cache"] == "miss"


async def test_cache_hit_is_logged_without_provider(
    client: httpx.AsyncClient, app: FastAPI, groq: respx.Route
) -> None:
    headers = await auth_headers(client)
    await _post(client, headers)
    await _post(client, headers)
    async with app.state.session_factory() as session:
        rows = (await session.scalars(select(RequestLog).order_by(RequestLog.id))).all()
    assert [(r.cache, r.provider) for r in rows] == [(None, "groq"), ("exact", None)]
    assert rows[1].status_code == 200
    assert (rows[1].prompt_tokens, rows[1].completion_tokens) == (7, 3)
    assert rows[1].attempts == 0

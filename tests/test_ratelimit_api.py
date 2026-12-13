"""Step 2.5 end to end: per-key limits, 429 with Retry-After, rate-limit headers."""

import httpx
import pytest
import respx
from fastapi import FastAPI
from sqlalchemy import select

from app.db.models import RequestLog
from tests.conftest import ADMIN_HEADERS

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_OK = {
    "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 3, "completion_tokens": 2},
}


@pytest.fixture
def groq(respx_mock: respx.MockRouter) -> respx.Route:
    return respx_mock.post(GROQ_URL).mock(return_value=httpx.Response(200, json=GROQ_OK))


async def _key(client: httpx.AsyncClient, **limits: int) -> dict[str, str]:
    response = await client.post(
        "/admin/keys", json={"name": "limited", **limits}, headers=ADMIN_HEADERS
    )
    assert response.status_code == 201, response.text
    return {"Authorization": f"Bearer {response.json()['key']}"}


def _ask(question: str = "Hi") -> dict[str, object]:
    return {"model": "fast", "messages": [{"role": "user", "content": question}]}


async def test_admin_can_set_and_see_limits(client: httpx.AsyncClient) -> None:
    created = await client.post(
        "/admin/keys",
        json={"name": "x", "requests_per_minute": 5, "tokens_per_day": 1000},
        headers=ADMIN_HEADERS,
    )
    assert (created.json()["requests_per_minute"], created.json()["tokens_per_day"]) == (5, 1000)
    default = await client.post("/admin/keys", json={"name": "y"}, headers=ADMIN_HEADERS)
    assert default.json()["requests_per_minute"] is None  # null = gateway default


@pytest.mark.parametrize("limits", [{"requests_per_minute": 0}, {"tokens_per_day": -1}])
async def test_limits_must_be_positive(client: httpx.AsyncClient, limits: dict) -> None:
    response = await client.post("/admin/keys", json={"name": "x", **limits}, headers=ADMIN_HEADERS)
    assert response.status_code == 400


async def test_success_carries_rate_limit_headers(
    client: httpx.AsyncClient, groq: respx.Route
) -> None:
    headers = await _key(client, requests_per_minute=5, tokens_per_day=1000)
    response = await client.post("/v1/chat/completions", json=_ask(), headers=headers)
    assert response.status_code == 200
    assert response.headers["x-ratelimit-limit-requests"] == "5"
    assert response.headers["x-ratelimit-remaining-requests"] == "4"
    assert response.headers["x-ratelimit-limit-tokens"] == "1000"
    assert response.headers["x-ratelimit-remaining-tokens"] == "1000"


async def test_requests_per_minute_limit(
    client: httpx.AsyncClient, app: FastAPI, groq: respx.Route
) -> None:
    headers = await _key(client, requests_per_minute=2)
    for question in ("a", "b"):
        ok = await client.post("/v1/chat/completions", json=_ask(question), headers=headers)
        assert ok.status_code == 200
    blocked = await client.post("/v1/chat/completions", json=_ask("c"), headers=headers)

    assert blocked.status_code == 429
    error = blocked.json()["error"]
    assert (error["type"], error["code"]) == ("rate_limit_error", "rate_limit_exceeded")
    assert "requests per minute" in error["message"]
    assert 1 <= int(blocked.headers["retry-after"]) <= 60
    assert groq.call_count == 2

    async with app.state.session_factory() as session:
        statuses = (await session.scalars(select(RequestLog.status_code))).all()
    assert sorted(statuses) == [200, 200, 429]


async def test_tokens_per_day_limit_still_allows_cache_hits(
    client: httpx.AsyncClient, groq: respx.Route
) -> None:
    headers = await _key(client, tokens_per_day=5)
    first = await client.post("/v1/chat/completions", json=_ask("same"), headers=headers)
    assert first.status_code == 200  # uses all 5 tokens

    cached = await client.post("/v1/chat/completions", json=_ask("same"), headers=headers)
    assert cached.status_code == 200
    assert cached.headers["x-cache"] == "exact"  # free, so still allowed

    blocked = await client.post("/v1/chat/completions", json=_ask("new"), headers=headers)
    assert blocked.status_code == 429
    assert "tokens per day" in blocked.json()["error"]["message"]
    assert int(blocked.headers["retry-after"]) >= 1
    assert groq.call_count == 1


async def test_keys_have_separate_budgets(client: httpx.AsyncClient, groq: respx.Route) -> None:
    first = await _key(client, requests_per_minute=1)
    second = await _key(client, requests_per_minute=1)
    assert (await client.post("/v1/chat/completions", json=_ask(), headers=first)).is_success
    assert (await client.post("/v1/chat/completions", json=_ask(), headers=second)).is_success

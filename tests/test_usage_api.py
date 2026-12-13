"""Step 2.6 end to end: cost per request and GET /v1/usage for the calling key."""

from decimal import Decimal

import httpx
import pytest
import respx
from fastapi import FastAPI
from sqlalchemy import select

from app.db.models import RequestLog
from tests.conftest import auth_headers

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/gemini-4-hydrogen:generateContent"
)
GROQ_OK = {
    "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 30_000, "completion_tokens": 10_000},
}
GEMINI_OK = {
    "candidates": [{"content": {"parts": [{"text": "hi"}]}, "finishReason": "STOP"}],
    "usageMetadata": {"promptTokenCount": 1000, "candidatesTokenCount": 500},
}
# fixture prices: groq gpt-oss-20b $1 in / $2 out; gemini-4-hydrogen $10 / $20 per 1M
# (kept under the default 200k tokens/day limit)
GROQ_COST = Decimal("0.05")  # 0.03 * 1 + 0.01 * 2
GEMINI_COST = Decimal("0.02")  # 0.001 * 10 + 0.0005 * 20


@pytest.fixture
def providers(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(GROQ_URL).mock(return_value=httpx.Response(200, json=GROQ_OK))
    respx_mock.post(GEMINI_URL).mock(return_value=httpx.Response(200, json=GEMINI_OK))


def _ask(model: str, question: str = "Hi") -> dict[str, object]:
    return {"model": model, "messages": [{"role": "user", "content": question}]}


async def _rows(app: FastAPI) -> list[RequestLog]:
    async with app.state.session_factory() as session:
        return list((await session.scalars(select(RequestLog).order_by(RequestLog.id))).all())


async def test_cost_is_stored_and_returned_in_a_header(
    client: httpx.AsyncClient, app: FastAPI, providers: None
) -> None:
    headers = await auth_headers(client)
    response = await client.post("/v1/chat/completions", json=_ask("fast"), headers=headers)
    assert Decimal(response.headers["x-gateway-cost-usd"]) == GROQ_COST
    [row] = await _rows(app)
    assert row.cost_usd == GROQ_COST
    assert row.cost_saved_usd is None
    assert row.upstream_model == "openai/gpt-oss-20b"


async def test_cache_hit_costs_nothing_and_records_the_saving(
    client: httpx.AsyncClient, app: FastAPI, providers: None
) -> None:
    headers = await auth_headers(client)
    await client.post("/v1/chat/completions", json=_ask("fast"), headers=headers)
    hit = await client.post("/v1/chat/completions", json=_ask("fast"), headers=headers)
    assert hit.headers["x-cache"] == "exact"
    assert Decimal(hit.headers["x-gateway-cost-usd"]) == 0
    _, cached = await _rows(app)
    assert cached.cost_usd == 0
    assert cached.cost_saved_usd == GROQ_COST


async def test_failed_call_has_no_cost(
    client: httpx.AsyncClient, app: FastAPI, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(GROQ_URL).mock(return_value=httpx.Response(400, json={"error": {}}))
    headers = await auth_headers(client)
    await client.post("/v1/chat/completions", json=_ask("fast"), headers=headers)
    [row] = await _rows(app)
    assert row.cost_usd is None


async def test_usage_requires_an_api_key(client: httpx.AsyncClient) -> None:
    assert (await client.get("/v1/usage")).status_code == 401


async def test_usage_totals_by_model_and_by_day(client: httpx.AsyncClient, providers: None) -> None:
    headers = await auth_headers(client)
    await client.post("/v1/chat/completions", json=_ask("fast", "a"), headers=headers)
    await client.post("/v1/chat/completions", json=_ask("fast", "a"), headers=headers)  # hit
    await client.post("/v1/chat/completions", json=_ask("smart", "b"), headers=headers)

    response = await client.get("/v1/usage", headers=headers)
    assert response.status_code == 200
    usage = response.json()
    assert usage["object"] == "usage"
    assert usage["days"] == 30
    totals = usage["totals"]
    assert totals["requests"] == 3
    assert totals["cache_hits"] == 1
    assert totals["prompt_tokens"] == 61_000
    assert totals["completion_tokens"] == 20_500
    assert totals["total_tokens"] == 81_500
    assert Decimal(str(totals["cost_usd"])) == GROQ_COST + GEMINI_COST
    assert Decimal(str(totals["cost_saved_usd"])) == GROQ_COST

    by_model = {m["model"]: m for m in usage["by_model"]}
    assert by_model["fast"]["requests"] == 2
    assert Decimal(str(by_model["smart"]["cost_usd"])) == GEMINI_COST
    assert len(usage["by_day"]) == 1
    assert usage["by_day"][0]["requests"] == 3


async def test_usage_only_shows_the_calling_key(client: httpx.AsyncClient, providers: None) -> None:
    mine = await auth_headers(client)
    other = await auth_headers(client)
    await client.post("/v1/chat/completions", json=_ask("fast"), headers=other)
    usage = (await client.get("/v1/usage", headers=mine)).json()
    assert usage["totals"]["requests"] == 0
    assert usage["totals"]["cost_usd"] == 0
    assert usage["by_model"] == []


@pytest.mark.parametrize("days", [0, 91, "x"])
async def test_usage_days_is_validated(client: httpx.AsyncClient, days: object) -> None:
    headers = await auth_headers(client)
    response = await client.get("/v1/usage", params={"days": days}, headers=headers)
    assert response.status_code == 400

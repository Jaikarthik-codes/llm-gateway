"""Step 3.2: GET /admin/stats summarises the last N hours of traffic."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import httpx
import pytest
from fastapi import FastAPI

from app.db.models import RequestLog
from tests.conftest import ADMIN_HEADERS


def _row(minutes_ago: int, **fields: object) -> RequestLog:
    defaults: dict[str, object] = {
        "request_id": "r",
        "model": "fast",
        "latency_ms": 100,
        "status_code": 200,
        "created_at": datetime.now(UTC) - timedelta(minutes=minutes_ago),
    }
    return RequestLog(**{**defaults, **fields})


@pytest.fixture
async def traffic(app: FastAPI, client: httpx.AsyncClient) -> None:
    rows = [
        # provider calls
        _row(5, provider="groq", latency_ms=400, total_tokens=100, cost_usd=Decimal("0.01")),
        _row(10, provider="groq", latency_ms=600, total_tokens=200, cost_usd=Decimal("0.02")),
        _row(
            15,
            provider="gemini",
            latency_ms=800,
            total_tokens=300,
            cost_usd=Decimal("0.03"),
            fallback_used=True,
        ),
        # cache hits
        _row(
            20,
            cache="exact",
            latency_ms=20,
            total_tokens=100,
            cost_usd=Decimal(0),
            cost_saved_usd=Decimal("0.01"),
        ),
        _row(
            25,
            cache="semantic",
            latency_ms=60,
            total_tokens=100,
            cost_usd=Decimal(0),
            cost_saved_usd=Decimal("0.01"),
        ),
        # an error
        _row(30, provider="groq", latency_ms=120, status_code=502, error="provider_unavailable"),
        # outside the 24h window: ignored
        _row(60 * 25, provider="groq", latency_ms=9999, total_tokens=999),
    ]
    async with app.state.session_factory() as session:
        session.add_all(rows)
        await session.commit()


async def test_stats_require_admin(client: httpx.AsyncClient) -> None:
    assert (await client.get("/admin/stats")).status_code == 401


async def test_stats_summary(client: httpx.AsyncClient, traffic: None) -> None:
    response = await client.get("/admin/stats", headers=ADMIN_HEADERS)
    assert response.status_code == 200
    stats = response.json()

    assert stats["window_hours"] == 24
    assert stats["requests"] == 6
    assert stats["errors"] == 1
    assert stats["error_rate"] == pytest.approx(1 / 6)

    assert stats["cache"] == {
        "hits": 2,
        "exact_hits": 1,
        "semantic_hits": 1,
        "hit_rate": pytest.approx(2 / 5),  # hits / successful requests
    }
    latency = stats["latency_ms"]
    assert latency["avg"] == pytest.approx((400 + 600 + 800 + 20 + 60 + 120) / 6)
    assert latency["avg_cache_hit"] == pytest.approx(40)
    assert latency["avg_provider"] == pytest.approx(600)
    assert latency["p50"] == pytest.approx(260)  # median of 20, 60, 120, 400, 600, 800
    assert latency["p95"] > 600

    assert stats["tokens"] == 800
    assert stats["cost"] == {
        "spent_usd": pytest.approx(0.06),
        "saved_usd": pytest.approx(0.02),
    }
    assert stats["fallbacks"] == 1
    assert stats["providers"] == [
        {
            "provider": "groq",
            "requests": 2,
            "share": pytest.approx(2 / 3),
            "avg_latency_ms": pytest.approx(500),
        },
        {
            "provider": "gemini",
            "requests": 1,
            "share": pytest.approx(1 / 3),
            "avg_latency_ms": pytest.approx(800),
        },
    ]
    assert sum(point["requests"] for point in stats["timeline"]) == 6
    assert sum(point["cache_hits"] for point in stats["timeline"]) == 2


async def test_window_is_configurable(client: httpx.AsyncClient, traffic: None) -> None:
    stats = (await client.get("/admin/stats?hours=48", headers=ADMIN_HEADERS)).json()
    assert stats["requests"] == 7


async def test_empty_window(client: httpx.AsyncClient) -> None:
    stats = (await client.get("/admin/stats", headers=ADMIN_HEADERS)).json()
    assert stats["requests"] == 0
    assert stats["cache"]["hit_rate"] == 0
    assert stats["latency_ms"]["avg"] is None
    assert stats["providers"] == []
    assert stats["timeline"] == []


@pytest.mark.parametrize("hours", [0, 169])
async def test_hours_is_validated(client: httpx.AsyncClient, hours: int) -> None:
    response = await client.get(f"/admin/stats?hours={hours}", headers=ADMIN_HEADERS)
    assert response.status_code == 400

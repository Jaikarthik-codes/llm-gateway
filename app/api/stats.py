"""GET /admin/stats: gateway-wide numbers for the last N hours (dashboard data)."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Annotated

from fastapi import APIRouter, Query
from sqlalchemy import func, select

from app.api.deps import AdminDep, SessionDep
from app.db.models import RequestLog
from app.schemas.stats import (
    CacheStats,
    CostStats,
    GatewayStats,
    LatencyStats,
    ProviderShare,
    TimelinePoint,
)

router = APIRouter(prefix="/admin", tags=["admin"], dependencies=[AdminDep])

_OK = RequestLog.status_code < 400
_IS_HIT = RequestLog.cache.is_not(None)
_FROM_PROVIDER = RequestLog.provider.is_not(None) & RequestLog.cache.is_(None) & _OK


def _rate(part: int, whole: int) -> float:
    return part / whole if whole else 0.0


def _float(value: Decimal | float | None) -> float | None:
    return None if value is None else float(value)


@router.get("/stats", response_model=GatewayStats)
async def stats(
    session: SessionDep,
    hours: Annotated[int, Query(ge=1, le=168, description="Window size in hours")] = 24,
) -> GatewayStats:
    since = datetime.now(UTC) - timedelta(hours=hours)
    in_window = RequestLog.created_at >= since

    summary = (
        await session.execute(
            select(
                func.count().label("requests"),
                func.count().filter(~_OK).label("errors"),
                func.count().filter(_OK).label("ok"),
                func.count().filter(_IS_HIT).label("hits"),
                func.count().filter(RequestLog.cache == "exact").label("exact"),
                func.count().filter(RequestLog.cache == "semantic").label("semantic"),
                func.avg(RequestLog.latency_ms).label("avg"),
                func.percentile_cont(0.5).within_group(RequestLog.latency_ms).label("p50"),
                func.percentile_cont(0.95).within_group(RequestLog.latency_ms).label("p95"),
                func.avg(RequestLog.latency_ms).filter(_IS_HIT).label("avg_hit"),
                func.avg(RequestLog.latency_ms).filter(_FROM_PROVIDER).label("avg_provider"),
                func.coalesce(func.sum(RequestLog.total_tokens), 0).label("tokens"),
                func.coalesce(func.sum(RequestLog.cost_usd), 0).label("spent"),
                func.coalesce(func.sum(RequestLog.cost_saved_usd), 0).label("saved"),
                func.count().filter(RequestLog.fallback_used).label("fallbacks"),
            ).where(in_window)
        )
    ).one()

    provider_rows = (
        await session.execute(
            select(RequestLog.provider, func.count(), func.avg(RequestLog.latency_ms))
            .where(in_window, _FROM_PROVIDER)
            .group_by(RequestLog.provider)
            .order_by(func.count().desc(), RequestLog.provider)
        )
    ).all()
    answered = sum(count for _, count, _ in provider_rows)

    hour = func.date_trunc("hour", RequestLog.created_at)
    timeline_rows = (
        await session.execute(
            select(hour, func.count(), func.count().filter(_IS_HIT), func.count().filter(~_OK))
            .where(in_window)
            .group_by(hour)
            .order_by(hour)
        )
    ).all()

    return GatewayStats(
        window_hours=hours,
        since=since,
        requests=summary.requests,
        errors=summary.errors,
        error_rate=_rate(summary.errors, summary.requests),
        cache=CacheStats(
            hits=summary.hits,
            exact_hits=summary.exact,
            semantic_hits=summary.semantic,
            hit_rate=_rate(summary.hits, summary.ok),
        ),
        latency_ms=LatencyStats(
            avg=_float(summary.avg),
            p50=_float(summary.p50),
            p95=_float(summary.p95),
            avg_cache_hit=_float(summary.avg_hit),
            avg_provider=_float(summary.avg_provider),
        ),
        tokens=summary.tokens,
        cost=CostStats(spent_usd=float(summary.spent), saved_usd=float(summary.saved)),
        fallbacks=summary.fallbacks,
        providers=[
            ProviderShare(
                provider=provider,
                requests=count,
                share=_rate(count, answered),
                avg_latency_ms=float(avg_latency),
            )
            for provider, count, avg_latency in provider_rows
        ],
        timeline=[
            TimelinePoint(hour=h, requests=n, cache_hits=hits, errors=errors)
            for h, n, hits, errors in timeline_rows
        ],
    )

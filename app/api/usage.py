"""GET /v1/usage: requests, tokens and cost for the calling API key."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Annotated

from fastapi import APIRouter, Query
from sqlalchemy import Date, cast, func, select

from app.api.deps import ApiKeyDep, SessionDep
from app.db.models import RequestLog
from app.schemas.usage import DayUsage, ModelUsage, UsageReport, UsageTotals

router = APIRouter(prefix="/v1", tags=["usage"])

_COST = func.coalesce(func.sum(RequestLog.cost_usd), 0)
_TOKENS = func.coalesce(func.sum(RequestLog.total_tokens), 0)


def _usd(value: Decimal | int) -> float:
    return round(float(value), 8)


@router.get("/usage", response_model=UsageReport)
async def usage(
    api_key: ApiKeyDep,
    session: SessionDep,
    days: Annotated[int, Query(ge=1, le=90, description="How many days back to report")] = 30,
) -> UsageReport:
    since = datetime.now(UTC) - timedelta(days=days)
    mine = (RequestLog.api_key_id == api_key.id, RequestLog.created_at >= since)

    totals = (
        await session.execute(
            select(
                func.count(),
                func.count().filter(RequestLog.cache.is_not(None)),
                func.coalesce(func.sum(RequestLog.prompt_tokens), 0),
                func.coalesce(func.sum(RequestLog.completion_tokens), 0),
                _TOKENS,
                _COST,
                func.coalesce(func.sum(RequestLog.cost_saved_usd), 0),
            ).where(*mine)
        )
    ).one()

    by_model = await session.execute(
        select(RequestLog.model, func.count(), _TOKENS, _COST)
        .where(*mine)
        .group_by(RequestLog.model)
        .order_by(func.count().desc())
    )

    day = cast(func.timezone("UTC", RequestLog.created_at), Date)
    by_day = await session.execute(
        select(day, func.count(), _TOKENS, _COST).where(*mine).group_by(day).order_by(day)
    )

    return UsageReport(
        days=days,
        since=since,
        totals=UsageTotals(
            requests=totals[0],
            cache_hits=totals[1],
            prompt_tokens=totals[2],
            completion_tokens=totals[3],
            total_tokens=totals[4],
            cost_usd=_usd(totals[5]),
            cost_saved_usd=_usd(totals[6]),
        ),
        by_model=[
            ModelUsage(model=m, requests=n, total_tokens=t, cost_usd=_usd(c))
            for m, n, t, c in by_model
        ],
        by_day=[
            DayUsage(date=d, requests=n, total_tokens=t, cost_usd=_usd(c)) for d, n, t, c in by_day
        ],
    )

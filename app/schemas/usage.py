"""Response model for GET /v1/usage."""

import datetime as dt
from typing import Literal

from pydantic import BaseModel


class UsageTotals(BaseModel):
    requests: int
    cache_hits: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float
    cost_saved_usd: float


class ModelUsage(BaseModel):
    model: str | None
    requests: int
    total_tokens: int
    cost_usd: float


class DayUsage(BaseModel):
    date: dt.date
    requests: int
    total_tokens: int
    cost_usd: float


class UsageReport(BaseModel):
    object: Literal["usage"] = "usage"
    days: int
    since: dt.datetime
    totals: UsageTotals
    by_model: list[ModelUsage]
    by_day: list[DayUsage]

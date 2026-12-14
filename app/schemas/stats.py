"""Response model for GET /admin/stats."""

from datetime import datetime

from pydantic import BaseModel


class CacheStats(BaseModel):
    hits: int
    exact_hits: int
    semantic_hits: int
    hit_rate: float  # hits / successful requests


class LatencyStats(BaseModel):
    avg: float | None
    p50: float | None
    p95: float | None
    avg_cache_hit: float | None
    avg_provider: float | None


class CostStats(BaseModel):
    spent_usd: float
    saved_usd: float


class ProviderShare(BaseModel):
    provider: str
    requests: int
    share: float  # of requests answered by a provider
    avg_latency_ms: float


class TimelinePoint(BaseModel):
    hour: datetime
    requests: int
    cache_hits: int
    errors: int


class GatewayStats(BaseModel):
    window_hours: int
    since: datetime
    requests: int
    errors: int
    error_rate: float
    cache: CacheStats
    latency_ms: LatencyStats
    tokens: int
    cost: CostStats
    fallbacks: int
    providers: list[ProviderShare]
    timeline: list[TimelinePoint]

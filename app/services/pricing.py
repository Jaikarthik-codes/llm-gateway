"""Price table (USD per 1M tokens) and per-request cost.

Costs use Decimal, never float, so sums of many tiny amounts stay exact.
"""

from collections.abc import Mapping
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field

PER_MILLION = Decimal(1_000_000)


class Price(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    input: Decimal = Field(ge=0, description="USD per 1M prompt tokens")
    output: Decimal = Field(ge=0, description="USD per 1M completion tokens")


class PriceTable:
    def __init__(self, prices: Mapping[str, Mapping[str, Price]]) -> None:
        self._prices = {provider: dict(models) for provider, models in prices.items()}

    def has(self, provider: str, model: str) -> bool:
        return model in self._prices.get(provider, {})

    def cost(
        self, provider: str, model: str, prompt_tokens: int, completion_tokens: int
    ) -> Decimal | None:
        """Cost of one call, or None when the price is unknown (never a misleading 0)."""
        price = self._prices.get(provider, {}).get(model)
        if price is None:
            return None
        return (prompt_tokens * price.input + completion_tokens * price.output) / PER_MILLION

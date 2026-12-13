"""Step 2.6: price table from models.yaml and per-request cost."""

from decimal import Decimal
from pathlib import Path

import pytest

from app.config import ConfigError
from app.services.pricing import PriceTable
from app.services.router import load_models_config

FIXTURE = Path(__file__).parent / "fixtures" / "models.yaml"
REAL_CONFIG = Path(__file__).parent.parent / "models.yaml"


def test_cost_uses_input_and_output_prices() -> None:
    prices = load_models_config(FIXTURE).prices
    # 1M prompt tokens at $1 + 500k completion tokens at $2 = $2
    assert prices.cost("groq", "openai/gpt-oss-20b", 1_000_000, 500_000) == Decimal("2")
    assert prices.cost("groq", "openai/gpt-oss-20b", 3, 2) == Decimal("0.000007")


def test_unknown_price_is_none_not_zero() -> None:
    prices = load_models_config(FIXTURE).prices
    assert prices.cost("groq", "some-other-model", 10, 10) is None


def test_every_shipped_route_has_a_price() -> None:
    config = load_models_config(REAL_CONFIG)
    missing = [
        f"{r.provider}/{r.model}"
        for r in config.routes.values()
        if not config.prices.has(r.provider, r.model)
    ]
    assert missing == []


def test_negative_prices_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "models.yaml"
    path.write_text(
        "models:\n  a:\n    provider: groq\n    model: m\n"
        "prices:\n  groq:\n    m: {input: -1, output: 1}\n"
    )
    with pytest.raises(ConfigError, match="prices"):
        load_models_config(path)


def test_empty_price_table() -> None:
    table = PriceTable({})
    assert table.cost("groq", "m", 1, 1) is None

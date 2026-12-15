"""Token prices and what a call costs.

The provider's own figure wins when it reports one; the local table is the
fallback. Both are recorded, so a stale table is detectable (EDD §6.4).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

import yaml

PRICES_PATH: Final = Path(__file__).parent / "prices.yaml"

PER_MILLION: Final = 1_000_000


class CostSource(StrEnum):
    """Where a cost figure came from. Written to `llm_call.cost_source`."""

    PROVIDER = "provider"
    TABLE = "table"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class PriceTier:
    """Whole-request rates, inclusive of the input-token threshold."""

    min_input_tokens: int
    input_usd_per_million: float
    output_usd_per_million: float


@dataclass(frozen=True, slots=True)
class Price:
    """What one model charges, in US dollars per million tokens."""

    input_usd_per_million: float
    output_usd_per_million: float
    context_limit: int
    tiers: tuple[PriceTier, ...] = ()

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        input_rate, output_rate = self.input_usd_per_million, self.output_usd_per_million
        for tier in self.tiers:
            if input_tokens >= tier.min_input_tokens:
                input_rate, output_rate = tier.input_usd_per_million, tier.output_usd_per_million
        return (input_tokens * input_rate + output_tokens * output_rate) / PER_MILLION


def load_prices(path: Path = PRICES_PATH) -> dict[str, Price]:
    """Read the versioned price table, keyed by exact model id."""
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {
        model: Price(
            input_usd_per_million=float(entry["input_usd_per_million"]),
            output_usd_per_million=float(entry["output_usd_per_million"]),
            context_limit=int(entry["context_limit"]),
        )
        for model, entry in raw.items()
    }


def estimate_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    prices: dict[str, Price],
) -> tuple[float | None, CostSource]:
    """What the local table says this call cost, or None if the model is unlisted.

    An unlisted model is not an error: it means the run's cost has to come from
    the provider, and `unknown` in the ledger says so instead of pretending 0.
    """
    price = prices.get(model)
    if price is None:
        return None, CostSource.UNKNOWN
    return price.cost(input_tokens, output_tokens), CostSource.TABLE


def context_limit(model: str, prices: dict[str, Price]) -> int | None:
    """The model's context window, which the token budget needs (RNF-32)."""
    price = prices.get(model)
    return None if price is None else price.context_limit

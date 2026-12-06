"""Approximate USD cost of extraction from token counts.

Rates are copied from the private evals config
``configs/tier3_hermes_run3.yaml`` (dated 2026-10-11): USD per million input
and output tokens. Unknown models return None rather than a guessed price.
"""

from __future__ import annotations

from typing import Any

# USD per million tokens: (input, output). Source: memory-layer-evals
# configs/tier3_hermes_run3.yaml, 2026-10-11.
PRICES_USD_PER_MILLION: dict[str, tuple[float, float]] = {
    "claude-sonnet-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}

PRICE_SOURCE = "memory-layer-evals configs/tier3_hermes_run3.yaml (2026-10-11)"


def estimate_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Estimated USD for one model's tokens, or None when unpriced."""
    rates = PRICES_USD_PER_MILLION.get(model)
    if rates is None:
        return None
    input_rate, output_rate = rates
    return (input_tokens * input_rate + output_tokens * output_rate) / 1_000_000


def usage_with_cost(usage: dict[str, dict[str, int]]) -> dict[str, dict[str, Any]]:
    """Add estimated_usd to a ``summarize`` extraction_usage mapping."""
    priced: dict[str, dict[str, Any]] = {}
    for model, used in usage.items():
        row: dict[str, Any] = dict(used)
        row["estimated_usd"] = estimate_usd(
            model,
            int(used.get("input_tokens") or 0),
            int(used.get("output_tokens") or 0),
        )
        row["price_source"] = PRICE_SOURCE if row["estimated_usd"] is not None else None
        priced[model] = row
    return priced

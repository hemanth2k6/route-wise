"""Model pricing table and cost calculation utilities."""

from __future__ import annotations

PRICE_TABLE: dict[str, dict[str, float]] = {
    "cheap-model": {"input": 0.10, "output": 0.20},  # per 1M tokens
    "strong-model": {"input": 0.50, "output": 1.00},  # per 1M tokens
}


def calculate_cost(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> float:
    """Calculate the USD cost for a request given token counts and model pricing."""
    if model not in PRICE_TABLE:
        raise ValueError(f"Unknown model: {model}")
    if prompt_tokens < 0 or completion_tokens < 0:
        raise ValueError("Token counts must be non-negative")

    prices = PRICE_TABLE[model]
    return (
        prompt_tokens * prices["input"] + completion_tokens * prices["output"]
    ) / 1_000_000

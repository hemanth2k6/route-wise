"""Model pricing table and cost calculation utilities."""

from __future__ import annotations

PRICE_TABLE: dict[str, dict[str, float]] = {
    "cheap-model": {"input": 0.10, "output": 0.20},  # per 1M tokens
    "strong-model": {"input": 0.50, "output": 1.00},  # per 1M tokens
}

PROVIDER_PRICE_TABLE: dict[str, dict[str, float]] = {
    "gemini-2.5-flash-lite": {"input": 0.10, "output": 0.40},  # per 1M tokens
    "gemini-2.5-flash": {"input": 0.30, "output": 2.50},  # per 1M tokens
    "gemini-2.5-pro": {"input": 1.25, "output": 2.50},  # per 1M tokens
    "gemini-3.1-flash-lite": {"input": 0.25, "output": 1.50},  # per 1M tokens
    "gemini-3.5-flash-lite": {"input": 0.30, "output": 2.50},  # per 1M tokens
    "gemini-3-flash-preview": {"input": 0.50, "output": 3.00},  # per 1M tokens
}


def calculate_cost(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> float:
    """Calculate the USD cost for a request given token counts and model pricing."""
    prices = PRICE_TABLE.get(model) or PROVIDER_PRICE_TABLE.get(model)
    if prices is None:
        raise ValueError(f"Unknown model: {model}")
    if prompt_tokens < 0 or completion_tokens < 0:
        raise ValueError("Token counts must be non-negative")

    return (
        prompt_tokens * prices["input"] + completion_tokens * prices["output"]
    ) / 1_000_000

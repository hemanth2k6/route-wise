"""Rule-based model router for llm-gateway."""

from __future__ import annotations

CHEAP_MODEL = "cheap-model"
STRONG_MODEL = "strong-model"

CODE_INDICATORS = ("def ", "function ", "class ", "import ", "```")
HARD_KEYWORDS = ("analyze", "prove", "step by step", "derive", "explain why")
LONG_CONTEXT_THRESHOLD = 2000


def route(messages: list[dict]) -> tuple[str, str]:
    """Choose (model, reason) based on simple deterministic rules."""
    last_user_content = ""
    for message in reversed(messages):
        if message.get("role") == "user":
            last_user_content = message.get("content") or ""
            break

    if any(indicator in last_user_content for indicator in CODE_INDICATORS):
        return STRONG_MODEL, "has_code"

    lowered = last_user_content.lower()
    if any(keyword in lowered for keyword in HARD_KEYWORDS):
        return STRONG_MODEL, "hard_keyword"

    total_length = sum(len(message.get("content") or "") for message in messages)
    if total_length > LONG_CONTEXT_THRESHOLD:
        return STRONG_MODEL, "long_context"

    return CHEAP_MODEL, "simple_short"

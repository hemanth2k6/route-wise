import pytest

from llm_gateway.router import CHEAP_MODEL, STRONG_MODEL, route


@pytest.mark.parametrize(
    "content",
    [
        "Write def foo(): pass",
        "Here is function bar() {}",
        "Look at class MyClass:",
        "Please import json",
        "```python\nprint(1)\n```",
    ],
)
def test_route_detects_code_indicators(content: str) -> None:
    model, reason = route([{"role": "user", "content": content}])
    assert (model, reason) == (STRONG_MODEL, "has_code")


@pytest.mark.parametrize(
    "content",
    [
        "Analyze this trend",
        "Can you prove this theorem?",
        "Solve it step by step",
        "Derive the formula",
        "Explain why the sky is blue",
    ],
)
def test_route_detects_hard_keywords(content: str) -> None:
    model, reason = route([{"role": "user", "content": content}])
    assert (model, reason) == (STRONG_MODEL, "hard_keyword")


def test_route_detects_long_context() -> None:
    messages = [
        {"role": "system", "content": "a" * 1000},
        {"role": "user", "content": "b" * 1001},
    ]
    assert route(messages) == (STRONG_MODEL, "long_context")


def test_route_exact_2000_chars_is_simple_short() -> None:
    messages = [{"role": "user", "content": "x" * 2000}]
    assert route(messages) == (CHEAP_MODEL, "simple_short")


def test_route_checks_only_last_user_message_for_code_and_keywords() -> None:
    messages = [
        {"role": "user", "content": "def old_code(): pass"},
        {"role": "assistant", "content": "Sure"},
        {"role": "user", "content": "Thanks!"},
    ]
    assert route(messages) == (CHEAP_MODEL, "simple_short")


def test_route_rule_precedence() -> None:
    # Code takes precedence over hard keyword and long context
    content = "Analyze this: def f(): pass " + ("x" * 2500)
    assert route([{"role": "user", "content": content}]) == (STRONG_MODEL, "has_code")

    # Hard keyword takes precedence over long context
    content_kw = "Prove this: " + ("x" * 2500)
    assert route([{"role": "user", "content": content_kw}]) == (
        STRONG_MODEL,
        "hard_keyword",
    )

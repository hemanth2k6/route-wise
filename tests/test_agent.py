from contextlib import closing
import json

import pytest

import llm_gateway.main as main
from llm_gateway.agent import calculator, lookup, run_agent
from llm_gateway.db import get_connection


@pytest.fixture(autouse=True)
def clear_cache() -> None:
    main.RESPONSE_CACHE.clear()


def test_calculator_evaluates_basic_math() -> None:
    assert calculator("2 + 3 * 4") == "14"
    assert calculator("(10 - 2) / 4") == "2.0"
    assert calculator("-5 + 2.5") == "-2.5"


def test_calculator_rejects_unsafe_or_invalid_expressions() -> None:
    assert calculator("__import__('os').system('echo hi')").startswith("Error:")
    assert calculator("1 / 0").startswith("Error:")
    assert calculator("True + 1").startswith("Error:")


def test_lookup_returns_fact_or_not_found() -> None:
    assert lookup("earth_radius_km") == "6371"
    assert lookup("  WATER_BOILING_C ") == "100"
    assert "No fact found" in lookup("unknown_key")


@pytest.mark.anyio
async def test_run_agent_executes_tools_through_gateway_and_logs_costs(
    monkeypatch, tmp_path
) -> None:
    db_path = tmp_path / "agent.db"
    monkeypatch.setenv("LLM_GATEWAY_DB_PATH", str(db_path))

    scripted_replies = iter(
        [
            json.dumps({"tool": "lookup", "args": "earth_radius_km"}),
            json.dumps({"tool": "calculator", "args": "6371 * 2"}),
            json.dumps({"final_answer": "Earth's diameter is 12742 km."}),
        ]
    )

    seen_conversations: list[list[dict[str, str]]] = []

    async def fake_call_provider(
        model: str, messages: list[dict[str, str]], temperature: float = 0
    ) -> dict:
        seen_conversations.append(messages)
        return {
            "choices": [{"message": {"content": next(scripted_replies)}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50},
        }

    monkeypatch.setattr(main, "call_provider", fake_call_provider)

    result = await run_agent("What is Earth's diameter in km?")

    assert result == {
        "final_answer": "Earth's diameter is 12742 km.",
        "tools_called": ["lookup", "calculator"],
        "success": True,
    }
    assert len(seen_conversations) == 3
    assert "6371" in seen_conversations[1][-1]["content"]
    assert "12742" in seen_conversations[2][-1]["content"]

    with closing(get_connection(db_path)) as conn:
        rows = conn.execute("SELECT * FROM request_logs ORDER BY id").fetchall()

    assert len(rows) == 3
    assert all(row["status"] == "success" for row in rows)
    assert all(row["cost"] > 0 for row in rows)


@pytest.mark.anyio
async def test_run_agent_fails_when_max_iterations_exceeded(
    monkeypatch, tmp_path
) -> None:
    db_path = tmp_path / "agent_max_iter.db"
    monkeypatch.setenv("LLM_GATEWAY_DB_PATH", str(db_path))

    step = 0

    async def fake_call_provider(
        model: str, messages: list[dict[str, str]], temperature: float = 0
    ) -> dict:
        nonlocal step
        step += 1
        return {
            "choices": [
                {"message": {"content": json.dumps({"tool": "calculator", "args": f"{step} + 1"})}}
            ],
            "usage": {"prompt_tokens": 50, "completion_tokens": 20},
        }

    monkeypatch.setattr(main, "call_provider", fake_call_provider)

    result = await run_agent("Keep looping forever")

    assert result["success"] is False
    assert result["final_answer"] is None
    assert "Max iterations" in result["error"]
    assert result["tools_called"] == ["calculator"] * 6

    with closing(get_connection(db_path)) as conn:
        rows = conn.execute("SELECT * FROM request_logs").fetchall()

    assert len(rows) == 6

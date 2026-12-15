from collections import Counter
import json

import pytest

import llm_gateway.main as main
from eval import (
    answers_match,
    evaluate,
    evaluate_all_policies,
    load_tasks,
    print_summary,
    score_task,
)
from plot_results import DEFAULT_RESULT_FILES, load_eval_results, plot_cost_vs_pass_rate


def test_tasks_json_schema_and_difficulty_mix() -> None:
    tasks = load_tasks()
    assert len(tasks) == 20

    required_keys = {
        "id",
        "question",
        "expected_answer",
        "expected_tools",
        "max_steps",
        "difficulty",
    }
    for task in tasks:
        assert set(task.keys()) == required_keys
        assert set(task["expected_tools"]).issubset({"calculator", "lookup"})
        assert len(task["expected_tools"]) >= 1
        assert isinstance(task["max_steps"], int) and task["max_steps"] >= 1

    counts = Counter(task["difficulty"] for task in tasks)
    assert counts == {"easy": 8, "medium": 8, "hard": 4}


def test_answers_match_normalization() -> None:
    assert answers_match("482.80", "482.8") is True
    assert answers_match("12,742", "12742") is True
    assert answers_match("212.0", "212") is True
    assert answers_match("  Cheap-Model ", "cheap-model") is True
    assert answers_match("483", "482.8") is False
    assert answers_match(None, "482.8") is False


def test_score_task_passes_only_when_answer_matches() -> None:
    task = {
        "id": "t1",
        "question": "What is 17% of 2340 plus 85?",
        "expected_answer": "482.8",
        "expected_tools": ["calculator"],
        "max_steps": 2,
        "difficulty": "easy",
    }

    # Right answer even with extra tool and over max_steps -> still passes
    s1 = score_task(
        task,
        {"final_answer": "482.80", "tools_called": ["lookup", "calculator", "calculator"]},
    )
    assert s1["answer_score"] == 1
    assert s1["tool_score"] == 0
    assert s1["step_score"] == 0
    assert s1["passed"] is True

    # Wrong answer with exact tools and steps -> fails
    s2 = score_task(
        task,
        {"final_answer": "500", "tools_called": ["calculator"]},
    )
    assert s2["answer_score"] == 0
    assert s2["tool_score"] == 1
    assert s2["step_score"] == 1
    assert s2["passed"] is False


def test_evaluate_computes_metrics_and_prints_summary(capsys) -> None:
    tasks = load_tasks()[:2]

    def fake_runner(task: dict, policy: str) -> dict:
        assert policy == "router"
        if task["id"] == "t1":
            return {"final_answer": "482.8", "tools_called": ["calculator"]}
        return {"final_answer": "wrong", "tools_called": ["calculator"]}

    summary = evaluate(tasks, policy="router", runner=fake_runner)
    assert summary["pass_rate"] == pytest.approx(0.5)
    assert summary["avg_tool_score"] == pytest.approx(1.0)
    assert summary["avg_step_score"] == pytest.approx(1.0)

    print_summary(summary)
    out = capsys.readouterr().out
    assert "Policy: router" in out
    assert "pass_rate (answer): 50.00%" in out
    assert "avg tool_score: 1.00" in out
    assert "avg step_score: 1.00" in out


def test_evaluate_rejects_unknown_policy() -> None:
    with pytest.raises(ValueError):
        evaluate(load_tasks()[:1], policy="invalid_policy")


def test_evaluate_all_policies_runs_agent_sequentially_without_cache(
    monkeypatch, tmp_path, capsys
) -> None:
    db_path = tmp_path / "eval_run.db"
    monkeypatch.setenv("LLM_GATEWAY_DB_PATH", str(db_path))
    main.RESPONSE_CACHE.clear()

    tasks = [
        {
            "id": "t_easy",
            "question": "What is 2 + 3?",
            "expected_answer": "5",
            "expected_tools": ["calculator"],
            "max_steps": 2,
            "difficulty": "easy",
        },
        {
            "id": "t_code",
            "question": "Analyze 10 * 2",
            "expected_answer": "20",
            "expected_tools": ["calculator"],
            "max_steps": 2,
            "difficulty": "medium",
        },
    ]

    recorded_calls: list[tuple[str, float, str]] = []

    async def fake_call_provider(
        model: str, messages: list[dict[str, str]], temperature: float = 0
    ) -> dict:
        last_content = messages[-1]["content"]
        recorded_calls.append((model, temperature, last_content))
        if last_content.startswith("Tool 'calculator' result: "):
            value = last_content.split("result: ", 1)[1]
            reply = json.dumps({"final_answer": value})
        elif "2 + 3" in last_content:
            reply = json.dumps({"tool": "calculator", "args": "2 + 3"})
        else:
            reply = json.dumps({"tool": "calculator", "args": "10 * 2"})
        return {
            "choices": [{"message": {"content": reply}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 20},
        }

    monkeypatch.setattr(main, "call_provider", fake_call_provider)

    summaries = evaluate_all_policies(tasks, output_dir=tmp_path)

    assert [s["policy"] for s in summaries] == [
        "always_cheap",
        "always_strong",
        "router",
    ]
    assert all(s["pass_rate"] == 1.0 for s in summaries)
    assert all(s["avg_tool_score"] == 1.0 for s in summaries)
    assert all(s["avg_step_score"] == 1.0 for s in summaries)
    assert summaries[0]["total_cost"] < summaries[2]["total_cost"] < summaries[1]["total_cost"]

    # Every call used temperature=0 and caching was skipped
    assert len(recorded_calls) == 12
    assert all(temp == 0 for _, temp, _ in recorded_calls)
    assert main.RESPONSE_CACHE == {}

    # Models per policy (2 tasks * 2 agent iterations = 4 calls per policy):
    # always_cheap -> all cheap-model
    assert [m for m, _, _ in recorded_calls[:4]] == ["cheap-model"] * 4
    # always_strong -> all strong-model
    assert [m for m, _, _ in recorded_calls[4:8]] == ["strong-model"] * 4
    # router -> task 1 ("What is 2 + 3?") cheap, task 2 ("Analyze ...") strong on turn 1, cheap on tool-result turn
    assert recorded_calls[8][0] == "cheap-model"
    assert recorded_calls[10][0] == "strong-model"

    out = capsys.readouterr().out
    assert "Policy: always_cheap" in out
    assert "Policy: always_strong" in out
    assert "Policy: router" in out

    result_paths = [tmp_path / name for name in DEFAULT_RESULT_FILES]
    assert all(path.exists() for path in result_paths)

    loaded = load_eval_results(result_paths)
    png_path = plot_cost_vs_pass_rate(loaded, output_path=tmp_path / "results.png")
    assert png_path.exists()
    assert png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

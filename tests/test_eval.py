from collections import Counter

import pytest

from eval import answers_match, evaluate, load_tasks, print_summary, score_task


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

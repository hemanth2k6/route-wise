"""Evaluation harness scoring agent runs against tasks.json."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from contextlib import closing
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable

import httpx

from llm_gateway.agent import run_agent
from llm_gateway.db import get_connection
from llm_gateway.main import get_db_path

VALID_POLICIES = ("always_cheap", "always_strong", "router")
DEFAULT_TASKS_PATH = Path(__file__).parent / "tasks.json"


def load_tasks(path: str | Path = DEFAULT_TASKS_PATH) -> list[dict[str, Any]]:
    """Load evaluation tasks from JSON."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _to_decimal(value: Any) -> Decimal | None:
    if value is None or isinstance(value, bool):
        return None
    cleaned = str(value).strip().replace(",", "")
    if not cleaned:
        return None
    try:
        dec = Decimal(cleaned)
    except InvalidOperation:
        return None
    return dec if dec.is_finite() else None


def normalize_text(value: Any) -> str:
    """Normalize string values for comparison."""
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value).strip().lower())


def answers_match(actual: Any, expected: Any) -> bool:
    """Compare actual and expected answers with number and string normalization."""
    if actual is None:
        return False

    actual_num = _to_decimal(actual)
    expected_num = _to_decimal(expected)
    if actual_num is not None and expected_num is not None:
        return actual_num == expected_num

    return normalize_text(actual) == normalize_text(expected)


def score_task(task: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Score one agent result against a task definition."""
    tools_called = result.get("tools_called") or []

    answer_score = 1 if answers_match(result.get("final_answer"), task["expected_answer"]) else 0
    tool_score = 1 if set(tools_called) == set(task["expected_tools"]) else 0
    step_score = 1 if len(tools_called) <= task["max_steps"] else 0
    passed = answer_score == 1

    return {
        "id": task["id"],
        "difficulty": task["difficulty"],
        "answer_score": answer_score,
        "tool_score": tool_score,
        "step_score": step_score,
        "passed": passed,
    }


def run_agent_task(task: dict[str, Any], policy: str) -> dict[str, Any]:
    """Run one evaluation task through the agent with caching disabled."""
    try:
        return asyncio.run(
            run_agent(
                task["question"],
                policy=policy,
                bypass_cache=True,
            )
        )
    except httpx.HTTPError as exc:
        return {
            "final_answer": None,
            "error": str(exc),
            "tools_called": [],
            "success": False,
        }


def _get_max_log_id(db_path: Path) -> int:
    if not db_path.exists():
        return 0
    with closing(get_connection(db_path)) as conn:
        row = conn.execute(
            "SELECT COALESCE(MAX(id), 0) AS max_id FROM request_logs"
        ).fetchone()
    return int(row["max_id"]) if row else 0


def _get_cost_since(db_path: Path, after_id: int) -> float:
    if not db_path.exists():
        return 0.0
    with closing(get_connection(db_path)) as conn:
        row = conn.execute(
            "SELECT COALESCE(SUM(cost), 0.0) AS total_cost FROM request_logs WHERE id > ?",
            (after_id,),
        ).fetchone()
    return float(row["total_cost"]) if row else 0.0


def evaluate(
    tasks: list[dict[str, Any]],
    policy: str = "router",
    runner: Callable[[dict[str, Any], str], dict[str, Any]] | None = None,
    *,
    delay_seconds: float = 0.0,
) -> dict[str, Any]:
    """Run scoring across all tasks for a given routing policy."""
    if policy not in VALID_POLICIES:
        raise ValueError(f"Unknown policy '{policy}'. Expected one of {VALID_POLICIES}")
    if not tasks:
        raise ValueError("Task list must not be empty")

    db_path = get_db_path()
    start_log_id = _get_max_log_id(db_path)

    active_runner = runner or run_agent_task
    results: list[dict[str, Any]] = []
    for idx, task in enumerate(tasks):
        if idx > 0 and delay_seconds > 0:
            time.sleep(delay_seconds)
        results.append(score_task(task, active_runner(task, policy)))

    total = len(results)
    pass_rate = sum(item["answer_score"] for item in results) / total
    avg_tool_score = sum(item["tool_score"] for item in results) / total
    avg_step_score = sum(item["step_score"] for item in results) / total
    total_cost = _get_cost_since(db_path, start_log_id)

    return {
        "policy": policy,
        "total_tasks": total,
        "passed": sum(1 for item in results if item["passed"]),
        "pass_rate": pass_rate,
        "avg_tool_score": avg_tool_score,
        "avg_step_score": avg_step_score,
        "total_cost": total_cost,
        "cost_per_task": total_cost / total,
        "results": results,
    }


def save_summary(summary: dict[str, Any], output_dir: str | Path = ".") -> Path:
    """Save a policy evaluation summary to eval_<policy>.json."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"eval_{summary['policy']}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return out_path


def evaluate_all_policies(
    tasks: list[dict[str, Any]],
    policies: tuple[str, ...] = VALID_POLICIES,
    runner: Callable[[dict[str, Any], str], dict[str, Any]] | None = None,
    output_dir: str | Path | None = None,
    *,
    delay_seconds: float = 0.0,
) -> list[dict[str, Any]]:
    """Run evaluation sequentially for each policy and print per-policy summaries."""
    summaries: list[dict[str, Any]] = []
    for index, policy in enumerate(policies):
        if index > 0 and delay_seconds > 0:
            time.sleep(delay_seconds)
        summary = evaluate(
            tasks, policy=policy, runner=runner, delay_seconds=delay_seconds
        )
        if output_dir is not None:
            save_summary(summary, output_dir=output_dir)
        if index > 0:
            print()
        print_summary(summary)
        summaries.append(summary)
    return summaries


def print_summary(summary: dict[str, Any]) -> None:
    """Print evaluation summary metrics."""
    print(f"Policy: {summary['policy']}")
    print(f"Tasks: {summary['passed']}/{summary['total_tasks']}")
    print(f"pass_rate (answer): {summary['pass_rate']:.2%}")
    print(f"avg tool_score: {summary['avg_tool_score']:.2f}")
    print(f"avg step_score: {summary['avg_step_score']:.2f}")
    print(f"total_cost: ${summary.get('total_cost', 0.0):.6f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate llm-gateway agent tasks.")
    parser.add_argument(
        "--policy",
        choices=("all", *VALID_POLICIES),
        default="all",
        help="Routing policy to evaluate (default: all sequentially).",
    )
    parser.add_argument(
        "--tasks",
        default=str(DEFAULT_TASKS_PATH),
        help="Path to tasks.json.",
    )
    parser.add_argument(
        "--output-dir",
        default=".",
        help="Directory to write eval_<policy>.json result files.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=3.0,
        help="Seconds to pause between tasks to respect free-tier rate limits (default: 3.0).",
    )
    args = parser.parse_args()

    tasks = load_tasks(args.tasks)
    if args.policy == "all":
        evaluate_all_policies(
            tasks, output_dir=args.output_dir, delay_seconds=args.delay
        )
    else:
        summary = evaluate(tasks, policy=args.policy, delay_seconds=args.delay)
        save_summary(summary, output_dir=args.output_dir)
        print_summary(summary)


if __name__ == "__main__":
    main()

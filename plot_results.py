"""Generate a cost vs. pass-rate scatter plot from evaluation result JSONs."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEFAULT_RESULT_FILES = (
    "eval_always_cheap.json",
    "eval_always_strong.json",
    "eval_router.json",
)


def load_eval_results(paths: list[Path]) -> list[dict[str, Any]]:
    """Load evaluation summary JSON files from disk."""
    results: list[dict[str, Any]] = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(
                f"Missing evaluation result file: {path}. Run 'python eval.py' first."
            )
        with open(path, encoding="utf-8") as f:
            results.append(json.load(f))
    return results


def plot_cost_vs_pass_rate(
    summaries: list[dict[str, Any]],
    output_path: str | Path = "results.png",
    *,
    per_task: bool = False,
) -> Path:
    """Create and save a scatter plot of cost (x) vs. pass_rate (y)."""
    cost_key = "cost_per_task" if per_task else "total_cost"

    fig, ax = plt.subplots(figsize=(8, 5))

    for item in summaries:
        x = float(item.get(cost_key, item.get("cost", 0.0)))
        y = float(item["pass_rate"]) * 100.0
        policy = str(item["policy"])

        ax.scatter([x], [y], s=110, zorder=3)
        ax.annotate(
            policy,
            (x, y),
            textcoords="offset points",
            xytext=(8, 6),
            fontsize=10,
            fontweight="bold",
        )

    ax.set_title("LLM Gateway Policy Tradeoff: Cost vs. Pass Rate")
    ax.set_xlabel("Cost per Task ($ USD)" if per_task else "Total Cost ($ USD)")
    ax.set_ylabel("Pass Rate (%)")
    ax.set_ylim(-5, 108)
    ax.grid(True, linestyle="--", alpha=0.4, zorder=0)

    out = Path(output_path)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot cost vs. pass_rate across policy evaluation JSONs."
    )
    parser.add_argument(
        "--input-dir",
        default=".",
        help="Directory containing eval_always_cheap.json, eval_always_strong.json, eval_router.json.",
    )
    parser.add_argument(
        "--files",
        nargs="+",
        help="Explicit paths to the evaluation JSON files.",
    )
    parser.add_argument(
        "--output",
        default="results.png",
        help="Output PNG path (default: results.png).",
    )
    parser.add_argument(
        "--per-task",
        action="store_true",
        help="Plot cost_per_task on the x-axis instead of total_cost.",
    )
    args = parser.parse_args()

    if args.files:
        paths = [Path(p) for p in args.files]
    else:
        base = Path(args.input_dir)
        paths = [base / name for name in DEFAULT_RESULT_FILES]

    summaries = load_eval_results(paths)
    out = plot_cost_vs_pass_rate(summaries, output_path=args.output, per_task=args.per_task)
    print(f"Saved scatter plot to {out}")


if __name__ == "__main__":
    main()

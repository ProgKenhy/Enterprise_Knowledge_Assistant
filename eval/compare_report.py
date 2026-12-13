"""Recompute paired metrics from the reviewed dev results, without network access."""

import json
import math
import statistics
import sys
from pathlib import Path


def metrics(rows, mode):
    seconds = sorted(row[mode]["seconds"] for row in rows)
    grades = [row[mode]["correct"] for row in rows]
    return {
        "n": len(rows),
        "full": grades.count(2),
        "partial": grades.count(1),
        "wrong": grades.count(0),
        "correct": statistics.mean(grades),
        "false_refusals": sum(r["answerable"] and r[mode]["refused"] for r in rows),
        "right_refusals": sum(not r["answerable"] and r[mode]["refused"] for r in rows),
        "mean_s": statistics.mean(seconds),
        "p50_s": statistics.median(seconds),
        "p95_s": seconds[math.ceil(0.95 * len(seconds)) - 1],
    }


def compare(rows):
    changes = [r["agent"]["correct"] - r["rag"]["correct"] for r in rows]
    delays = [r["agent"]["seconds"] - r["rag"]["seconds"] for r in rows]
    rag = metrics(rows, "rag")
    agent = metrics(rows, "agent")
    gains = sum(r["agent"]["correct"] == 2 and r["rag"]["correct"] != 2 for r in rows)
    losses = sum(r["rag"]["correct"] == 2 and r["agent"]["correct"] != 2 for r in rows)
    # Exact two-sided McNemar test for paired full-credit outcomes.
    discordant = gains + losses
    tail = sum(math.comb(discordant, i) for i in range(min(gains, losses) + 1))
    return {
        "rag": rag,
        "agent": agent,
        "by_answerability": {
            name: {mode: metrics(subset, mode) for mode in ("rag", "agent")}
            for flag, name in [(True, "answerable"), (False, "unanswerable")]
            if (subset := [r for r in rows if r["answerable"] == flag])
        },
        "full_delta_pp": 100 * (gains - losses) / len(rows),
        "full_gains": gains,
        "full_losses": losses,
        "mcnemar_exact_p": min(1.0, 2 * tail / 2**discordant),
        "mean_change_pct": 100 * (agent["mean_s"] / rag["mean_s"] - 1),
        "better": [r["id"] for r, d in zip(rows, changes, strict=True) if d > 0],
        "worse": [r["id"] for r, d in zip(rows, changes, strict=True) if d < 0],
        "equal": changes.count(0),
        "slower": sum(t > 0 for t in delays),
        "median_delta_s": statistics.median(delays),
        "mean_delta_s": statistics.mean(delays),
        "rewrites": {n: sum(r["rewrites"] == n for r in rows) for n in range(3)},
    }


if __name__ == "__main__":
    data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    print(json.dumps(compare(data["rows"]), indent=2))

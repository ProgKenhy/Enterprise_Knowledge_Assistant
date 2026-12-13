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
    return {
        "rag": metrics(rows, "rag"),
        "agent": metrics(rows, "agent"),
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

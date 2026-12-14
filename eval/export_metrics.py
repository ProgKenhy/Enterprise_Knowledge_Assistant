"""Publish only aggregate dev metrics through the node_exporter textfile collector."""

import argparse
import json
from pathlib import Path

from prometheus_client import CollectorRegistry, Gauge, write_to_textfile

from eval.compare_report import compare

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "eval/results"


def export(retrieval: Path, judged: Path, paired: Path, output: Path):
    search = json.loads(retrieval.read_text(encoding="utf-8"))
    with judged.open(encoding="utf-8") as source:
        answers = json.loads(next(source))
    comparison = json.loads(paired.read_text(encoding="utf-8"))
    rows = comparison["rows"]
    if (
        search["split"] != "dev"
        or answers["split"] != "dev"
        or not search["dataset_sha256"] == answers["dataset_sha256"] == comparison["dataset"]
        or len({row["id"] for row in rows}) != len(rows)
        or len(rows) != comparison["dev_n"]
    ):
        raise ValueError("Expected complete reports on the same dev dataset")
    registry = CollectorRegistry()
    metric = Gauge("eka_eval_score", "Offline dev snapshot", ["run", "metric"], registry=registry)
    for name, value in {
        "hit5": search["metrics"]["chunk"]["hit@5"],
        "mrr": search["metrics"]["mrr"],
        "n": search["metrics"]["n"],
    }.items():
        metric.labels("retrieval", name).set(value)
    for name in ("faithful_rate", "average_correct", "n"):
        metric.labels("judged", name).set(answers["metrics"][name])
    report = compare(rows)
    for mode in ("rag", "agent"):
        stats = report[mode]
        metric.labels(mode, "full_rate").set(stats["full"] / stats["n"])
        for name in ("n", "false_refusals", "p95_s"):
            metric.labels(mode, name).set(stats[name])
    metric.labels("agent", "max_attempts").set(comparison["max_attempts"])
    output.parent.mkdir(exist_ok=True, parents=True)
    write_to_textfile(str(output), registry)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--retrieval", type=Path, default=RESULTS / "retrieval/dev/hybrid_rerank.json"
    )
    parser.add_argument(
        "--judged", type=Path, default=RESULTS / "answers/answer_v1/judged_dev.jsonl"
    )
    parser.add_argument("--paired", type=Path, default=RESULTS / "agent/dev_shupp.json")
    args = parser.parse_args()
    export(args.retrieval, args.judged, args.paired, ROOT / "monitoring/quality/dev.prom")

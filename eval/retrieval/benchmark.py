#!/usr/bin/env python3
"""Generate a dataset, index its corpus, run retrieval modes, and print metrics."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from eval.dataset.build import build_dataset, read_jsonl, write_jsonl  # noqa: E402
from eval.env import load_eval_env  # noqa: E402


def _run(command: list[str], env: dict[str, str]) -> None:
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Build and validate the dataset, upload its corpus, then benchmark all retrieval modes."
        )
    )
    parser.add_argument("--config", type=Path, default=ROOT / ".env")
    parser.add_argument("--corpus", type=Path, default=ROOT / "eval" / "corpus")
    parser.add_argument(
        "--candidates", type=Path, default=ROOT / "eval" / "data" / "candidates.jsonl"
    )
    parser.add_argument("--dataset", type=Path, default=ROOT / "eval" / "data" / "dataset.jsonl")
    parser.add_argument(
        "--mapping", type=Path, default=ROOT / "eval" / "data" / "document_ids.json"
    )
    parser.add_argument("--results-dir", type=Path, default=ROOT / "eval" / "results" / "retrieval")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--dev-ratio", type=float, default=0.8)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument(
        "--confirm-test-tenant",
        action="store_true",
        help="Confirm EVAL_USERNAME belongs to a dedicated test tenant",
    )
    args = parser.parse_args()
    if not args.confirm_test_tenant:
        parser.error("refusing to upload corpus without --confirm-test-tenant")
    if not 0 < args.dev_ratio < 1:
        parser.error("--dev-ratio must be between 0 and 1")
    if not args.corpus.is_dir():
        raise FileNotFoundError(f"Corpus directory does not exist: {args.corpus}")

    load_eval_env(args.config)
    required_settings = (
        "EVAL_API_BASE_URL",
        "EVAL_USERNAME",
        "EVAL_PASSWORD",
    )
    missing = [key for key in required_settings if not os.environ.get(key)]
    if missing:
        raise ValueError(f"Missing settings in {args.config}: {', '.join(missing)}")

    env = os.environ.copy()
    env["QDRANT_URL"] = env.get("EVAL_QDRANT_URL", "http://localhost:6333")
    candidates_path = args.candidates if args.candidates.is_absolute() else ROOT / args.candidates
    dataset_path = args.dataset if args.dataset.is_absolute() else ROOT / args.dataset
    corpus_path = args.corpus if args.corpus.is_absolute() else ROOT / args.corpus
    mapping_path = args.mapping if args.mapping.is_absolute() else ROOT / args.mapping
    results_dir = args.results_dir if args.results_dir.is_absolute() else ROOT / args.results_dir

    candidates = read_jsonl(candidates_path)
    print(f"Using {len(candidates)} saved candidates from {candidates_path}.", flush=True)

    dataset = build_dataset(candidates, args.seed, args.dev_ratio)
    write_jsonl(dataset_path, dataset)
    print(
        f"Created {dataset_path}: {len(dataset)} answerable questions "
        f"(dev={sum(item['split'] == 'dev' for item in dataset)}, "
        f"test={sum(item['split'] == 'test' for item in dataset)}).",
        flush=True,
    )

    validator_command = [
        sys.executable,
        str(ROOT / "eval" / "dataset" / "validate.py"),
        "--corpus",
        str(corpus_path),
        "--dataset",
        str(dataset_path),
        "--min-total",
        "2",
        "--min-unanswerable",
        "0",
    ]
    _run(validator_command, env)

    uploader_command = [
        sys.executable,
        str(ROOT / "eval" / "dataset" / "upload.py"),
        "--corpus",
        str(corpus_path),
        "--mapping",
        str(mapping_path),
        "--confirm-test-tenant",
    ]
    _run(uploader_command, env)

    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    tenant_id = mapping.get("tenant_id")
    if not isinstance(tenant_id, str) or not tenant_id:
        raise ValueError(f"{mapping_path} does not contain a tenant_id")
    document_ids = mapping.get("documents")
    if not isinstance(document_ids, dict):
        raise ValueError(f"{mapping_path} does not contain a documents mapping")
    required_sources = {record["source"] for record in dataset if record["split"] == args.split}
    missing_sources = required_sources - document_ids.keys()
    if missing_sources:
        raise ValueError(
            f"{mapping_path} is missing dataset source(s): {', '.join(sorted(missing_sources))}"
        )

    split_results_dir = results_dir / args.split
    results: dict[str, dict[str, Any]] = {}
    for mode in ("dense", "sparse", "hybrid"):
        command = [
            sys.executable,
            "-m",
            "eval.retrieval.run",
            "--tenant-id",
            tenant_id,
            "--dataset",
            str(dataset_path),
            "--document-ids",
            str(mapping_path),
            "--output",
            str(split_results_dir / f"{mode}.json"),
            "--mode",
            mode,
            "--split",
            args.split,
        ]
        _run(command, env)
        result_path = split_results_dir / f"{mode}.json"
        results[mode] = json.loads(result_path.read_text(encoding="utf-8"))["metrics"]

    dataset_hash = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    summary = {
        "dataset_path": (
            dataset_path.relative_to(ROOT).as_posix()
            if dataset_path.is_relative_to(ROOT)
            else str(dataset_path)
        ),
        "dataset_sha256": dataset_hash,
        "split": args.split,
        "results": results,
    }
    split_results_dir.mkdir(parents=True, exist_ok=True)
    (split_results_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"\nRetrieval metrics — {args.split} (n={results['dense']['n']})")
    print("| mode | Hit@5 | Hit@10 | MRR | Doc Hit@5 | Doc Hit@10 |")
    print("|---|---:|---:|---:|---:|---:|")
    for mode, metrics in results.items():
        print(
            f"| {mode} | {metrics['chunk']['hit@5']:.4f} | "
            f"{metrics['chunk']['hit@10']:.4f} | {metrics['mrr']:.4f} | "
            f"{metrics['document']['hit@5']:.4f} | "
            f"{metrics['document']['hit@10']:.4f} |"
        )
    print(f"\nPer-query results and summary saved under {split_results_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

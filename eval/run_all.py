#!/usr/bin/env python3
"""Generate a dataset, index its corpus, run retrieval modes, and print metrics."""

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SUPPORTED_ENV_KEYS = {
    "EVAL_API_BASE_URL",
    "EVAL_USERNAME",
    "EVAL_PASSWORD",
    "EVAL_EXPECTED_TENANT_ID",
    "EVAL_LLM_BASE_URL",
    "EVAL_LLM_MODEL",
    "EVAL_LLM_API_KEY",
    "EVAL_LLM_JSON_MODE",
    "EVAL_QDRANT_URL",
}


def load_eval_env(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Create it with the API account and LLM settings listed in the README."
        )

    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if "=" not in stripped:
            raise ValueError(f"{path}:{line_number}: expected KEY=value")
        key, value = stripped.split("=", 1)
        key = key.strip()
        value = value.strip()
        if key not in SUPPORTED_ENV_KEYS and key.startswith("EVAL_"):
            raise ValueError(f"{path}:{line_number}: unsupported setting {key!r}")
        if key not in SUPPORTED_ENV_KEYS:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ.setdefault(key, value)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line_number}: expected a JSON object")
        records.append(value)
    return records


def build_dataset(
    candidates: list[dict[str, Any]],
    seed: int,
    dev_ratio: float,
) -> list[dict[str, Any]]:
    if len(candidates) < 2:
        raise ValueError(
            f"Question generation produced only {len(candidates)} candidate(s); "
            "at least two are required for dev/test splits"
        )

    test_count = max(1, round(len(candidates) * (1 - dev_ratio)))
    test_indices = set(range(len(candidates)))
    shuffled_indices = list(test_indices)
    random.Random(seed).shuffle(shuffled_indices)
    test_indices = set(shuffled_indices[:test_count])

    dataset: list[dict[str, Any]] = []
    for index, candidate in enumerate(candidates):
        for field in ("question", "evidence", "reference_answer", "source"):
            if not isinstance(candidate.get(field), str) or not candidate[field].strip():
                raise ValueError(f"Candidate {index + 1} has an invalid {field}")
        dataset.append(
            {
                "id": f"q{index + 1:04d}",
                "split": "test" if index in test_indices else "dev",
                "question": candidate["question"],
                "source": candidate["source"],
                "evidence": candidate["evidence"],
                "reference_answer": candidate["reference_answer"],
                "answerable": True,
            }
        )
    return dataset


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        delete=False,
    ) as temporary_file:
        temp_path = Path(temporary_file.name)
        for record in records:
            temporary_file.write(json.dumps(record, ensure_ascii=False) + "\n")
    os.replace(temp_path, path)


def _run(command: list[str], env: dict[str, str]) -> None:
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / ".env")
    parser.add_argument("--corpus", type=Path, default=ROOT / "eval" / "corpus")
    parser.add_argument("--dataset", type=Path, default=ROOT / "eval" / "dataset.jsonl")
    parser.add_argument("--mapping", type=Path, default=ROOT / "eval" / "document_ids.json")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "eval" / "results")
    parser.add_argument("--count", type=int, default=60, help="Question candidates to request")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--dev-ratio", type=float, default=0.8)
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--json-mode", action="store_true")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument(
        "--confirm-test-tenant",
        action="store_true",
        help="Confirm EVAL_USERNAME belongs to a dedicated test tenant",
    )
    args = parser.parse_args()
    if not args.confirm_test_tenant:
        parser.error("refusing to upload corpus without --confirm-test-tenant")
    if args.count < 2:
        parser.error("--count must be at least 2")
    if not 0 < args.dev_ratio < 1:
        parser.error("--dev-ratio must be between 0 and 1")
    if not args.corpus.is_dir():
        raise FileNotFoundError(f"Corpus directory does not exist: {args.corpus}")

    load_eval_env(args.config)
    required_settings = (
        "EVAL_API_BASE_URL",
        "EVAL_USERNAME",
        "EVAL_PASSWORD",
        "EVAL_LLM_BASE_URL",
        "EVAL_LLM_MODEL",
        "EVAL_LLM_API_KEY",
    )
    missing = [key for key in required_settings if not os.environ.get(key)]
    if missing:
        raise ValueError(f"Missing settings in {args.config}: {', '.join(missing)}")

    env = os.environ.copy()
    env["QDRANT_URL"] = env.get("EVAL_QDRANT_URL", "http://localhost:6333")
    dataset_path = args.dataset if args.dataset.is_absolute() else ROOT / args.dataset
    corpus_path = args.corpus if args.corpus.is_absolute() else ROOT / args.corpus
    mapping_path = args.mapping if args.mapping.is_absolute() else ROOT / args.mapping
    results_dir = args.results_dir if args.results_dir.is_absolute() else ROOT / args.results_dir

    print("Generating evaluation questions...", flush=True)
    with tempfile.TemporaryDirectory(prefix="eka-eval-") as temp_dir:
        candidates_path = Path(temp_dir) / "candidates.jsonl"
        generator_command = [
            sys.executable,
            str(ROOT / "scripts" / "generate_eval_questions.py"),
            "--corpus",
            str(corpus_path),
            "--output",
            str(candidates_path),
            "--count",
            str(args.count),
            "--seed",
            str(args.seed),
            "--timeout",
            str(args.timeout),
        ]
        if args.json_mode or os.environ.get("EVAL_LLM_JSON_MODE", "").lower() in {
            "1",
            "true",
            "yes",
        }:
            generator_command.append("--json-mode")
        _run(generator_command, env)
        candidates = read_jsonl(candidates_path)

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
        str(ROOT / "scripts" / "validate_eval_dataset.py"),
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
        str(ROOT / "scripts" / "upload_corpus.py"),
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

    results: dict[str, dict[str, Any]] = {}
    for mode in ("dense", "sparse", "hybrid"):
        command = [
            sys.executable,
            str(ROOT / "eval" / "run_retrieval.py"),
            "--tenant-id",
            tenant_id,
            "--dataset",
            str(dataset_path),
            "--document-ids",
            str(mapping_path),
            "--output",
            str(results_dir / f"{args.split}_{mode}.json"),
            "--mode",
            mode,
            "--split",
            args.split,
        ]
        _run(command, env)
        result_path = results_dir / f"{args.split}_{mode}.json"
        results[mode] = json.loads(result_path.read_text(encoding="utf-8"))["metrics"]

    dataset_hash = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    summary = {
        "dataset_path": str(dataset_path),
        "dataset_sha256": dataset_hash,
        "split": args.split,
        "results": results,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / f"{args.split}_summary.json").write_text(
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
    print(f"\nPer-query results and summary saved under {results_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

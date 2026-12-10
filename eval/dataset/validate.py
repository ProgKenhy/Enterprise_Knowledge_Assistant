#!/usr/bin/env python3
"""Validate eval/data/dataset.jsonl fields, evidence, and minimum dataset size."""

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

SOURCE_TYPES = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".html": "html",
    ".htm": "html",
    ".md": "markdown",
    ".txt": "markdown",
}


async def load_child_texts(corpus_dir: Path) -> dict[str, list[str]]:
    from eka.core.indexing.loaders import get_loader
    from eka.core.indexing.splitters.hierarchical import HierarchicalSplitter

    splitter = HierarchicalSplitter(
        parent_chunk_size=1500,
        child_chunk_size=400,
        child_overlap=50,
    )
    texts_by_source: dict[str, list[str]] = {}
    for path in sorted(corpus_dir.iterdir(), key=lambda item: item.name.casefold()):
        source_type = SOURCE_TYPES.get(path.suffix.lower())
        if not path.is_file() or source_type is None:
            continue
        raw_document = await get_loader(source_type).load(str(path))
        texts_by_source[path.name] = [
            chunk.text
            for chunk in splitter.split(raw_document.text, {"source": path.name})
            if chunk.chunk_type == "child"
        ]
    return texts_by_source


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Line {line_number}: invalid JSON: {exc}") from exc
        if not isinstance(record, dict):
            raise ValueError(f"Line {line_number}: each record must be a JSON object")
        records.append(record)
    return records


def validate_records(
    records: list[dict[str, Any]],
    child_texts: dict[str, list[str]],
    min_total: int,
    min_unanswerable: int,
) -> list[str]:
    errors: list[str] = []
    ids: set[str] = set()
    questions: set[str] = set()
    unanswerable = 0
    for index, record in enumerate(records, start=1):
        prefix = f"Record {index}"
        required = {
            "id",
            "split",
            "question",
            "source",
            "evidence",
            "reference_answer",
            "answerable",
        }
        missing = required - record.keys()
        if missing:
            errors.append(f"{prefix}: missing fields {sorted(missing)}")
            continue
        if not isinstance(record["id"], str) or not record["id"].strip():
            errors.append(f"{prefix}: id must be a non-empty string")
        elif record["id"] in ids:
            errors.append(f"{prefix}: duplicate id {record['id']!r}")
        else:
            ids.add(record["id"])
        if record["split"] not in {"dev", "test"}:
            errors.append(f"{prefix}: split must be dev or test")
        if not isinstance(record["question"], str) or not record["question"].strip():
            errors.append(f"{prefix}: question must be a non-empty string")
        else:
            normalized_question = re.sub(r"\s+", " ", record["question"]).casefold()
            if normalized_question in questions:
                errors.append(f"{prefix}: duplicate question")
            questions.add(normalized_question)
        if not isinstance(record["answerable"], bool):
            errors.append(f"{prefix}: answerable must be boolean")
            continue
        if record["answerable"]:
            source = record["source"]
            evidence = record["evidence"]
            if not isinstance(source, str) or source not in child_texts:
                errors.append(f"{prefix}: source must name a corpus file")
            elif not isinstance(evidence, str) or not evidence.strip():
                errors.append(f"{prefix}: answerable records need non-empty evidence")
            elif not any(evidence in text for text in child_texts[source]):
                errors.append(f"{prefix}: evidence is not an exact substring of any child chunk")
            if (
                not isinstance(record["reference_answer"], str)
                or not record["reference_answer"].strip()
            ):
                errors.append(f"{prefix}: answerable records need a reference_answer")
        else:
            unanswerable += 1
            if record["source"] is not None or record["evidence"] is not None:
                errors.append(f"{prefix}: unanswerable records must use null source and evidence")
            if record["reference_answer"] is not None and record["reference_answer"] != "":
                errors.append(f"{prefix}: unanswerable records must not include a reference answer")

    if len(records) < min_total:
        errors.append(f"Dataset has {len(records)} records; minimum is {min_total}")
    if unanswerable < min_unanswerable:
        errors.append(
            f"Dataset has {unanswerable} unanswerable records; minimum is {min_unanswerable}"
        )
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "eval" / "data" / "dataset.jsonl")
    parser.add_argument("--corpus", type=Path, default=ROOT / "eval" / "corpus")
    parser.add_argument("--min-total", type=int, default=40)
    parser.add_argument("--min-unanswerable", type=int, default=8)
    args = parser.parse_args()
    records = read_jsonl(args.dataset)
    child_texts = asyncio.run(load_child_texts(args.corpus))
    errors = validate_records(
        records,
        child_texts,
        args.min_total,
        args.min_unanswerable,
    )
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1

    split_counts = {
        split: sum(record["split"] == split for record in records) for split in ("dev", "test")
    }
    answerable_count = sum(record["answerable"] for record in records)
    print(
        f"Valid: {len(records)} questions "
        f"(dev={split_counts['dev']}, test={split_counts['test']}), "
        f"answerable={answerable_count}, unanswerable={len(records) - answerable_count}"
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as exc:
        print(f"Validation failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

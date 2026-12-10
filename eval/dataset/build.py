import json
import os
import random
import tempfile
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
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
            f"Candidate file contains only {len(candidates)} candidate(s); "
            "at least two are required for dev/test splits"
        )

    test_count = max(1, round(len(candidates) * (1 - dev_ratio)))
    shuffled_indices = list(range(len(candidates)))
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

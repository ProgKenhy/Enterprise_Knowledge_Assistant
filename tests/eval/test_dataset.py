import os

import pytest

from eval.dataset.build import build_dataset
from eval.env import load_eval_env


def _candidate(index: int) -> dict[str, str]:
    return {
        "question": f"Question {index}?",
        "source": "guide.pdf",
        "evidence": f"Evidence {index}.",
        "reference_answer": f"Answer {index}.",
    }


def test_build_dataset_assigns_reproducible_dev_and_test_splits():
    candidates = [_candidate(index) for index in range(10)]

    dataset = build_dataset(candidates, seed=7, dev_ratio=0.8)
    repeat = build_dataset(candidates, seed=7, dev_ratio=0.8)

    assert dataset == repeat
    assert sum(record["split"] == "dev" for record in dataset) == 8
    assert sum(record["split"] == "test" for record in dataset) == 2
    assert all(record["answerable"] for record in dataset)
    assert "chunk" not in dataset[0]


def test_build_dataset_rejects_too_few_questions():
    with pytest.raises(ValueError, match="at least two"):
        build_dataset([_candidate(1)], seed=1, dev_ratio=0.8)


def test_load_eval_env_reads_quoted_values_and_preserves_environment(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "POSTGRES_HOST=localhost\n"
        "EVAL_API_BASE_URL='https://example.test/api'\n"
        "EVAL_USERNAME=admin@example.test\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("EVAL_USERNAME", "override@example.test")

    load_eval_env(env_file)

    assert os.environ["EVAL_API_BASE_URL"] == "https://example.test/api"
    assert os.environ["EVAL_USERNAME"] == "override@example.test"


def test_load_eval_env_rejects_unknown_eval_settings(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("EVAL_MISSPELLED=value\n", encoding="utf-8")

    with pytest.raises(ValueError, match="unsupported setting 'EVAL_MISSPELLED'"):
        load_eval_env(env_file)

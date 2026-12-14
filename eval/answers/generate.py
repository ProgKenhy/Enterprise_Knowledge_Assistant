#!/usr/bin/env python3
"""Generate RAG answers and save the exact context used for generation."""

import argparse
import asyncio
import datetime as dt
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from eka.config import get_settings  # noqa: E402
from eka.core.rag.generator import ANSWER_PROMPT_VERSION, OpenAIGenerator  # noqa: E402
from eka.core.rag.retriever import HybridRetriever  # noqa: E402
from eval.env import load_eval_env  # noqa: E402

Mode = Literal["hybrid", "dense", "sparse"]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record, dict):
            raise ValueError(f"{path}:{line_number}: expected a JSON object")
        records.append(record)
    return records


async def run(
    retriever: HybridRetriever,
    generator: OpenAIGenerator,
    dataset: list[dict[str, Any]],
    tenant_id: UUID,
    mode: Mode,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for question in dataset:
        chunks = await retriever.retrieve(question["question"], tenant_id, mode=mode)
        context = generator.format_context(chunks)
        answer = await generator.generate(question["question"], chunks)
        records.append(
            {
                "id": question["id"],
                "split": question["split"],
                "question": question["question"],
                "answerable": question["answerable"],
                "source": question.get("source"),
                "reference_answer": question.get("reference_answer"),
                "context": context,
                "answer": answer,
                "retrieved_chunk_ids": [chunk.chunk_id for chunk in chunks],
            }
        )
    return records


async def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / ".env")
    parser.add_argument("--tenant-id", required=True, type=UUID)
    parser.add_argument("--dataset", type=Path, default=ROOT / "eval" / "data" / "dataset.jsonl")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--mode", choices=("hybrid", "dense", "sparse"), default="hybrid")
    parser.add_argument("--version", default=ANSWER_PROMPT_VERSION)
    parser.add_argument("--collection")
    parser.add_argument("--include-parent-context", action="store_true")
    parser.add_argument("--answer-base-url")
    parser.add_argument("--answer-model")
    parser.add_argument("--answer-api-key")
    parser.add_argument("--answer-max-tokens", type=int)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )
    args = parser.parse_args()

    load_eval_env(args.config)
    settings = get_settings()
    settings.QDRANT_URL = os.environ.get("EVAL_QDRANT_URL", "http://localhost:6333")
    dataset_path = args.dataset if args.dataset.is_absolute() else ROOT / args.dataset
    dataset = [record for record in read_jsonl(dataset_path) if record["split"] == args.split]
    if args.collection:
        settings.QDRANT_COLLECTION = args.collection
    answer_base_url = args.answer_base_url or os.environ.get("EVAL_ANSWER_BASE_URL")
    answer_model = args.answer_model or os.environ.get("EVAL_ANSWER_MODEL")
    answer_api_key = args.answer_api_key or os.environ.get("EVAL_ANSWER_API_KEY")
    if answer_base_url:
        settings.OPENAI_BASE_URL = answer_base_url
    if answer_model:
        settings.LLM_MODEL = answer_model
    if answer_api_key:
        settings.OPENAI_API_KEY = answer_api_key
    retriever = HybridRetriever()
    generator = OpenAIGenerator(include_parent_context=args.include_parent_context)
    answer_max_tokens = args.answer_max_tokens
    if answer_max_tokens is None:
        env_max_tokens = os.environ.get("EVAL_ANSWER_MAX_TOKENS")
        if env_max_tokens:
            answer_max_tokens = int(env_max_tokens)
    if answer_base_url:
        generator.base_url = answer_base_url.rstrip("/")
    if answer_model:
        generator.model = answer_model
    if answer_api_key:
        generator.api_key = answer_api_key
    if answer_max_tokens:
        settings = get_settings()
        settings.LLM_MAX_TOKENS = answer_max_tokens
    records = await run(retriever, generator, dataset, args.tenant_id, args.mode)

    output = (
        args.output or ROOT / "eval" / "results" / "answers" / args.version / f"{args.split}.jsonl"
    )
    output = output if output.is_absolute() else ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "dataset_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        "dataset_path": (
            dataset_path.relative_to(ROOT).as_posix()
            if dataset_path.is_relative_to(ROOT)
            else str(dataset_path)
        ),
        "created_at": dt.datetime.now(dt.UTC).isoformat(),
        "tenant_id": str(args.tenant_id),
        "split": args.split,
        "mode": args.mode,
        "prompt_version": ANSWER_PROMPT_VERSION,
        "include_parent_context": args.include_parent_context,
        "answer_model": generator.model,
        "embedding_models": {
            "dense": retriever.dense_model_name,
            "sparse": retriever.sparse_model_name,
        },
        "qdrant_collection": settings.QDRANT_COLLECTION,
    }
    with output.open("w", encoding="utf-8") as output_file:
        output_file.write(json.dumps(metadata, ensure_ascii=False) + "\n")
        for record in records:
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Saved {len(records)} answers with contexts to {output}")


if __name__ == "__main__":
    asyncio.run(_main())

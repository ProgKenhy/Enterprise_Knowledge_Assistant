#!/usr/bin/env python3
"""Compare hierarchical chunk sizes and parent-context generation on dev/test."""

import argparse
import asyncio
import datetime as dt
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any
from uuid import UUID, uuid5

import tiktoken

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from eka.config import get_settings  # noqa: E402
from eka.core.chat_options import chat_options  # noqa: E402
from eka.core.indexing.pipeline import IndexingPipeline  # noqa: E402
from eka.core.indexing.vector_store import close_qdrant, init_qdrant  # noqa: E402
from eka.core.rag.generator import ANSWER_PROMPT_VERSION, OpenAIGenerator  # noqa: E402
from eka.core.rag.retriever import HybridRetriever  # noqa: E402
from eka.prompts import VERSIONS  # noqa: E402
from eval.answers.generate import read_jsonl as read_dataset  # noqa: E402
from eval.answers.generate import run as run_generation  # noqa: E402
from eval.answers.judge import judge_one  # noqa: E402
from eval.answers.judge import summarize as summarize_answers  # noqa: E402
from eval.env import load_eval_env  # noqa: E402
from eval.retrieval.run import run as run_retrieval  # noqa: E402
from eval.retrieval.run import summarize as summarize_retrieval  # noqa: E402

SOURCE_TYPES = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".html": "html",
    ".htm": "html",
    ".md": "markdown",
    ".txt": "txt",
}
ENCODER = tiktoken.get_encoding("cl100k_base")


def workspace_path(path: Path) -> str:
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def parse_child_sizes(raw: str) -> list[int]:
    try:
        sizes = [int(value.strip()) for value in raw.split(",")]
    except ValueError as exc:
        raise ValueError("--child-sizes must be comma-separated integers") from exc
    if not sizes or any(size <= 0 for size in sizes) or len(set(sizes)) != len(sizes):
        raise ValueError("--child-sizes must contain distinct positive integers")
    return sizes


def validate_test_configuration(
    split: str,
    child_sizes: list[int],
    parent_context: str,
) -> None:
    if split != "test":
        return
    is_full_test = len(child_sizes) == 2 and 400 in child_sizes
    is_selected_continuation = (
        len(child_sizes) == 1 and child_sizes[0] != 400 and parent_context != "both"
    )
    if not (is_full_test or is_selected_continuation):
        raise ValueError(
            "For test, pass baseline 400 and one selected child size, or pass only "
            "the selected size with --parent-context off/on to continue a partial run"
        )


def write_jsonl(path: Path, metadata: dict[str, Any], records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output_file:
        output_file.write(json.dumps(metadata, ensure_ascii=False) + "\n")
        for record in records:
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")


def resolve_model_settings(generator: OpenAIGenerator, args: argparse.Namespace) -> None:
    settings = get_settings()
    answer_base_url = args.answer_base_url or os.environ.get("EVAL_ANSWER_BASE_URL")
    answer_model = args.answer_model or os.environ.get("EVAL_ANSWER_MODEL")
    answer_api_key = args.answer_api_key or os.environ.get("EVAL_ANSWER_API_KEY")
    max_tokens = args.answer_max_tokens or int(os.environ.get("EVAL_ANSWER_MAX_TOKENS", "0"))
    if answer_base_url:
        generator.base_url = answer_base_url.rstrip("/")
    if answer_model:
        generator.model = answer_model
    if answer_api_key:
        generator.api_key = answer_api_key
    if max_tokens:
        settings.LLM_MAX_TOKENS = max_tokens


def configure_answer_settings(args: argparse.Namespace) -> None:
    settings = get_settings()
    answer_base_url = args.answer_base_url or os.environ.get("EVAL_ANSWER_BASE_URL")
    answer_model = args.answer_model or os.environ.get("EVAL_ANSWER_MODEL")
    answer_api_key = args.answer_api_key or os.environ.get("EVAL_ANSWER_API_KEY")
    max_tokens = args.answer_max_tokens or int(os.environ.get("EVAL_ANSWER_MAX_TOKENS", "0"))
    if answer_base_url:
        settings.OPENAI_BASE_URL = answer_base_url
    if answer_model:
        settings.LLM_MODEL = answer_model
    if answer_api_key:
        settings.OPENAI_API_KEY = answer_api_key
    if max_tokens:
        settings.LLM_MAX_TOKENS = max_tokens


def judge_settings() -> tuple[str, str, str]:
    base_url = os.environ.get("EVAL_JUDGE_BASE_URL") or os.environ.get("EVAL_LLM_BASE_URL", "")
    model = os.environ.get("EVAL_JUDGE_MODEL") or os.environ.get("EVAL_LLM_MODEL", "")
    api_key = os.environ.get("EVAL_JUDGE_API_KEY") or os.environ.get("EVAL_LLM_API_KEY", "")
    if not base_url or not model:
        raise ValueError("Configure EVAL_JUDGE_BASE_URL and EVAL_JUDGE_MODEL in .env")
    return base_url, model, api_key


async def index_configuration(
    corpus: Path,
    collection: str,
    tenant_id: UUID,
    document_ids: dict[str, str],
    parent_size: int,
    child_size: int,
    overlap: int,
    qdrant_url: str,
    qdrant_api_key: str | None,
) -> tuple[int, float]:
    settings = get_settings()
    pipeline = IndexingPipeline(
        collection=collection,
        parent_chunk_size=parent_size,
        child_chunk_size=child_size,
        child_overlap=overlap,
    )
    await pipeline.dense.embed_batch(["warmup"])
    await pipeline.sparse.embed_batch(["warmup"])

    await close_qdrant()
    started = time.perf_counter()
    await init_qdrant(qdrant_url, collection, settings.EMBEDDING_DIM, qdrant_api_key)
    total_chunks = 0
    files = sorted(corpus.iterdir(), key=lambda item: item.name.casefold())
    supported_files = [
        path for path in files if path.is_file() and path.suffix.lower() in SOURCE_TYPES
    ]
    if not supported_files:
        raise ValueError(f"No supported files in corpus: {corpus}")

    for path in supported_files:
        document_id = document_ids.get(path.name)
        if not document_id:
            raise ValueError(f"document_ids mapping has no entry for {path.name}")
        total_chunks += await pipeline.run(
            document_id=UUID(document_id),
            tenant_id=tenant_id,
            file_path=str(path),
            source_type=SOURCE_TYPES[path.suffix.lower()],
        )
    return total_chunks, time.perf_counter() - started


async def run_experiments(args: argparse.Namespace) -> dict[str, Any]:
    settings = get_settings()
    qdrant_url = os.environ.get("EVAL_QDRANT_URL", "http://localhost:6333")
    qdrant_api_key = settings.QDRANT_API_KEY
    settings.QDRANT_URL = qdrant_url
    dataset_path = args.dataset if args.dataset.is_absolute() else ROOT / args.dataset
    corpus_path = args.corpus if args.corpus.is_absolute() else ROOT / args.corpus
    mapping_path = (
        args.document_ids if args.document_ids.is_absolute() else ROOT / args.document_ids
    )
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    tenant_id = UUID(mapping["tenant_id"])
    document_ids: dict[str, str] = dict(mapping["documents"])
    for path in corpus_path.iterdir():
        if path.is_file() and path.suffix.lower() in SOURCE_TYPES:
            document_ids.setdefault(path.name, str(uuid5(tenant_id, path.name)))
    dataset = [item for item in read_dataset(dataset_path) if item["split"] == args.split]
    answerable_dataset = [item for item in dataset if item["answerable"]]
    if not dataset:
        raise ValueError(f"No {args.split} records in {dataset_path}")

    run_id = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    run_output_dir = output_dir / args.split / run_id
    dataset_hash = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    generator = None
    judge_model = None
    if not args.skip_answers:
        configure_answer_settings(args)
        generator = OpenAIGenerator()
        resolve_model_settings(generator, args)
        judge_base_url, judge_model, judge_api_key = judge_settings()
    retriever: HybridRetriever | None = None
    results: list[dict[str, Any]] = []
    sizes = args.child_sizes

    validate_test_configuration(args.split, sizes, args.parent_context)

    for child_size in sizes:
        collection = f"eka_c{child_size}_{run_id.lower()}"
        print(
            f"Indexing parent={args.parent_size}, child={child_size}, "
            f"overlap={args.overlap} into {collection}",
            flush=True,
        )
        chunk_count, indexing_seconds = await index_configuration(
            corpus_path,
            collection,
            tenant_id,
            document_ids,
            args.parent_size,
            child_size,
            args.overlap,
            qdrant_url,
            qdrant_api_key,
        )
        settings.QDRANT_COLLECTION = collection
        retriever = HybridRetriever()
        retrieval_records = await run_retrieval(
            retriever,
            answerable_dataset,
            tenant_id,
            document_ids,
            "hybrid",
        )
        retrieval_metrics = summarize_retrieval(retrieval_records, (5, 10))
        retrieval_path = run_output_dir / f"retrieval_c{child_size}.json"
        retrieval_path.parent.mkdir(parents=True, exist_ok=True)
        retrieval_path.write_text(
            json.dumps(
                {
                    "dataset_sha256": dataset_hash,
                    "created_at": dt.datetime.now(dt.UTC).isoformat(),
                    "split": args.split,
                    "collection": collection,
                    "parent_chunk_size": args.parent_size,
                    "child_chunk_size": child_size,
                    "child_overlap": args.overlap,
                    "indexing_seconds": indexing_seconds,
                    "indexed_child_chunks": chunk_count,
                    "retrieval_metrics": retrieval_metrics,
                    "results": retrieval_records,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        config_results: list[dict[str, Any]] = []
        if not args.skip_answers:
            assert retriever is not None and generator is not None and judge_model is not None
            context_modes = (
                (False, True) if args.parent_context == "both" else (args.parent_context == "on",)
            )
            for include_parent_context in context_modes:
                generator.include_parent_context = include_parent_context
                answer_records = await run_generation(
                    retriever,
                    generator,
                    dataset,
                    tenant_id,
                    "hybrid",
                )
                context_token_counts = [
                    len(ENCODER.encode(record["context"])) for record in answer_records
                ]
                judged = [
                    {
                        **record,
                        "judge": judge_one(
                            judge_base_url,
                            judge_model,
                            judge_api_key,
                            record,
                            args.timeout,
                        ),
                    }
                    for record in answer_records
                ]
                answer_metrics = summarize_answers(judged)
                parent_label = "on" if include_parent_context else "off"
                answer_path = run_output_dir / f"answers_c{child_size}_parent-{parent_label}.jsonl"
                metadata = {
                    "dataset_sha256": dataset_hash,
                    "created_at": dt.datetime.now(dt.UTC).isoformat(),
                    "tenant_id": str(tenant_id),
                    "split": args.split,
                    "mode": "hybrid",
                    "prompt_version": ANSWER_PROMPT_VERSION,
                    "judge_prompt_version": VERSIONS["judge"],
                    "answer_model": generator.model if generator is not None else None,
                    "answer_max_tokens": settings.LLM_MAX_TOKENS,
                    "judge_model": judge_model,
                    "judge_temperature": chat_options(judge_base_url, 0).get("temperature"),
                    "qdrant_collection": collection,
                    "parent_chunk_size": args.parent_size,
                    "child_chunk_size": child_size,
                    "child_overlap": args.overlap,
                    "include_parent_context": include_parent_context,
                    "avg_context_tokens": (
                        sum(context_token_counts) / len(context_token_counts)
                        if context_token_counts
                        else 0
                    ),
                    "metrics": answer_metrics,
                }
                write_jsonl(answer_path, metadata, judged)
                config_results.append(
                    {
                        "include_parent_context": include_parent_context,
                        "avg_context_tokens": metadata["avg_context_tokens"],
                        **answer_metrics,
                        "answers_file": workspace_path(answer_path),
                    }
                )

        results.append(
            {
                "parent_chunk_size": args.parent_size,
                "child_chunk_size": child_size,
                "child_overlap": args.overlap,
                "collection": collection,
                "indexing_seconds": indexing_seconds,
                "indexed_child_chunks": chunk_count,
                "retrieval": retrieval_metrics,
                "answer_variants": config_results,
                "retrieval_file": workspace_path(retrieval_path),
            }
        )
        print(
            f"c{child_size}: Hit@5={retrieval_metrics['chunk']['hit@5']:.4f}, "
            f"MRR={retrieval_metrics['mrr']:.4f}, chunks={chunk_count}, "
            f"index={indexing_seconds:.1f}s",
            flush=True,
        )

    await close_qdrant()
    summary = {
        "run_id": run_id,
        "dataset_path": workspace_path(dataset_path),
        "dataset_sha256": dataset_hash,
        "split": args.split,
        "mode": "hybrid",
        "embedding_models": {
            "dense": settings.EMBEDDING_DENSE_MODEL,
            "sparse": settings.EMBEDDING_SPARSE_MODEL,
        },
        "answer_model": generator.model,
        "answer_max_tokens": settings.LLM_MAX_TOKENS,
        "judge_model": judge_model if not args.skip_answers else None,
        "parent_chunk_size": args.parent_size,
        "child_overlap": args.overlap,
        "document_ids": document_ids,
        "configs": results,
    }
    summary_path = run_output_dir / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Saved experiment summary to {summary_path}")
    return summary


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / ".env")
    parser.add_argument("--corpus", type=Path, default=ROOT / "eval" / "corpus")
    parser.add_argument("--dataset", type=Path, default=ROOT / "eval" / "data" / "dataset.jsonl")
    parser.add_argument(
        "--document-ids", type=Path, default=ROOT / "eval" / "data" / "document_ids.json"
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "eval" / "results" / "chunking")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--child-sizes")
    parser.add_argument(
        "--parent-context",
        choices=("both", "off", "on"),
        default="both",
        help="Evaluate child context, parent context, or both answer-generation variants",
    )
    parser.add_argument("--parent-size", type=int, default=1500)
    parser.add_argument("--overlap", type=int, default=50)
    parser.add_argument("--answer-base-url")
    parser.add_argument("--answer-model")
    parser.add_argument("--answer-api-key")
    parser.add_argument("--answer-max-tokens", type=int)
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--skip-answers", action="store_true")
    args = parser.parse_args()

    load_eval_env(args.config)
    args.child_sizes = parse_child_sizes(args.child_sizes or ("400,200,600"))
    if args.parent_size <= 0 or args.overlap < 0:
        parser.error("--parent-size must be positive and --overlap non-negative")
    if any(args.overlap >= child_size for child_size in args.child_sizes):
        parser.error("--overlap must be smaller than every child size")
    await run_experiments(args)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (OSError, ValueError, KeyError) as exc:
        print(f"Chunk experiment failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

#!/usr/bin/env python3
"""Run per-query dense, sparse, or hybrid retrieval evaluation on the dev split."""

import argparse
import asyncio
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from eka.config import get_settings  # noqa: E402
from eka.core.rag.retriever import HybridRetriever  # noqa: E402
from eval.metrics import hit_at_k, reciprocal_rank  # noqa: E402

Mode = Literal["hybrid", "dense", "sparse"]
DEFAULT_DATASET = ROOT / "eval" / "data" / "dataset.jsonl"
DEFAULT_DOCUMENT_IDS = ROOT / "eval" / "data" / "document_ids.json"


def norm(text: str) -> str:
    return " ".join(text.lower().split())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").split("\n"), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record, dict):
            raise ValueError(f"{path}:{line_number}: expected a JSON object")
        records.append(record)
    return records


async def run(
    retriever: HybridRetriever,
    dataset: list[dict[str, Any]],
    tenant_id: UUID,
    doc_ids: dict[str, str],
    mode: Mode,
    k: int = 10,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for question in dataset:
        if not question["answerable"]:
            continue
        chunks = await retriever.retrieve(question["question"], tenant_id, mode=mode)
        evidence = norm(question["evidence"])
        expected_document_id = doc_ids[question["source"]]
        top_chunks = chunks[:k]
        chunk_flags = [
            str(chunk.document_id) == expected_document_id
            and (evidence in norm(chunk.text) or evidence in norm(chunk.parent_text or ""))
            for chunk in top_chunks
        ]
        document_flags = [str(chunk.document_id) == expected_document_id for chunk in top_chunks]
        records.append(
            {
                "id": question["id"],
                "split": question["split"],
                "flags": chunk_flags,
                "document_flags": document_flags,
            }
        )
    return records


def summarize(records: list[dict[str, Any]], k_values: tuple[int, ...]) -> dict[str, Any]:
    if not records:
        raise ValueError("No answerable questions found for the selected split")
    return {
        "n": len(records),
        "chunk": {
            f"hit@{k}": sum(hit_at_k(record["flags"], k) for record in records) / len(records)
            for k in k_values
        },
        "document": {
            f"hit@{k}": sum(hit_at_k(record["document_flags"], k) for record in records)
            / len(records)
            for k in k_values
        },
        "mrr": sum(reciprocal_rank(record["flags"]) for record in records) / len(records),
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


async def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tenant-id", required=True, type=UUID)
    parser.add_argument("--mode", choices=("hybrid", "dense", "sparse"), required=True)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--document-ids", type=Path, default=DEFAULT_DOCUMENT_IDS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--collection")
    parser.add_argument(
        "--rerank",
        action="store_true",
        help="Enable the configured cross-encoder reranker for this run",
    )
    args = parser.parse_args()
    if args.k < 10:
        parser.error("--k must be at least 10 to report Hit@10")

    mapping = json.loads(args.document_ids.read_text(encoding="utf-8"))
    if UUID(mapping["tenant_id"]) != args.tenant_id:
        raise ValueError("The document ID mapping belongs to another tenant")
    doc_ids: dict[str, str] = mapping["documents"]
    dataset = [question for question in read_jsonl(args.dataset) if question["split"] == args.split]

    settings = get_settings()
    if args.collection:
        settings.QDRANT_COLLECTION = args.collection
    settings.RERANKER_ENABLED = args.rerank
    retriever = HybridRetriever()
    mode: Mode = args.mode
    results = await run(retriever, dataset, args.tenant_id, doc_ids, mode, args.k)
    output = args.output or ROOT / "eval" / "results" / "retrieval" / args.split / f"{mode}.json"
    payload: dict[str, Any] = {
        "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "dataset_path": str(args.dataset.relative_to(ROOT))
        if args.dataset.is_relative_to(ROOT)
        else str(args.dataset),
        "created_at": dt.datetime.now(dt.UTC).isoformat(),
        "tenant_id": str(args.tenant_id),
        "split": args.split,
        "embedding_models": {
            "dense": retriever.dense_model_name,
            "sparse": retriever.sparse_model_name,
        },
        "qdrant_collection": settings.QDRANT_COLLECTION,
        "mode": mode,
        "parameters": {
            "k": args.k,
            "retriever_top_k": retriever.top_k,
            "prefetch_limit_per_branch": retriever.top_k * 2,
            "rrf_k": 60 if mode == "hybrid" else None,
            "dense_search_hnsw_ef": 128 if mode in {"hybrid", "dense"} else None,
            "lexical_rerank": mode == "hybrid",
            "cross_encoder_rerank": settings.RERANKER_ENABLED,
            "reranker_model": settings.RERANKER_MODEL if settings.RERANKER_ENABLED else None,
            "rerank_top_k": settings.RERANK_TOP_K if settings.RERANKER_ENABLED else None,
        },
        "results": results,
    }

    _write_json(output, payload)
    saved_results = json.loads(output.read_text(encoding="utf-8"))
    saved_results["metrics"] = summarize(saved_results["results"], (5, 10))
    _write_json(output, saved_results)
    print(f"Saved {len(results)} answerable results to {output}")


if __name__ == "__main__":
    asyncio.run(_main())

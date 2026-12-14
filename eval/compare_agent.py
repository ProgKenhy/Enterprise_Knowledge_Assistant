"""Paired dev benchmark. Keep raw answers and contexts in a private local directory."""

import argparse
import asyncio
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from uuid import UUID

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eka.agent.graph import MAX_ATTEMPTS  # noqa: E402
from eka.config import settings  # noqa: E402
from eka.core.chat_options import chat_options  # noqa: E402
from eka.core.indexing.vector_store import close_qdrant  # noqa: E402
from eka.core.rag.generator import LLMProviderError  # noqa: E402
from eka.core.rag.pipeline import RAGQueryPipeline  # noqa: E402
from eka.prompts import VERSIONS  # noqa: E402
from eval.env import load_eval_env  # noqa: E402


class BenchmarkPipeline(RAGQueryPipeline):
    """Keep only one CPU reranking batch in memory while LLM requests overlap."""

    def __init__(self):
        super().__init__()
        self.search_lock = asyncio.Lock()

    async def search(self, query, tenant_id):
        async with self.search_lock:
            return await super().search(query, tenant_id)


async def measure(pipeline, question, tenant, agent):
    start = time.perf_counter()
    if agent:
        state = await pipeline.agent_graph.ainvoke({"question": question, "tenant_id": str(tenant)})
        if state.get("timed_out"):
            raise LLMProviderError("agent timeout")
        chunks = state["chunks"]
        answer = state["answer"]
    else:
        chunks = await pipeline.search(question, tenant)
        answer = await pipeline.generator.generate(question, chunks)
        state = {}
    return {
        "seconds": time.perf_counter() - start,
        "answer": answer,
        "rewrites": state.get("attempts", 0),
        "sufficient": state.get("sufficient"),
        "context": pipeline.generator.format_context(chunks),
        "ids": [c.chunk_id for c in chunks],
    }


async def run(out: Path, workers: int = 2):
    load_eval_env(ROOT / ".env")
    settings.QDRANT_URL = os.environ["EVAL_QDRANT_URL"]
    mapping = json.loads((ROOT / "eval/data/document_ids.json").read_text())
    tenant = UUID(mapping["tenant_id"])
    dataset = ROOT / "eval/data/dataset.jsonl"
    with dataset.open(encoding="utf-8") as source:
        dev = [q for q in map(json.loads, source) if q["split"] == "dev"]
    pipeline = BenchmarkPipeline()
    meta = {
        "model": settings.LLM_MODEL,
        "temperature": chat_options(pipeline.generator.base_url, settings.LLM_TEMPERATURE).get(
            "temperature"
        ),
        "dataset": hashlib.sha256(dataset.read_bytes()).hexdigest(),
        "collection": settings.QDRANT_COLLECTION,
        "reranker": settings.RERANKER_MODEL if settings.RERANKER_ENABLED else None,
        "top_k": [settings.RETRIEVAL_TOP_K, settings.RERANK_TOP_K],
        "workers": workers,
        "parallel_searches": 1,
        "max_attempts": MAX_ATTEMPTS,
        "prompt_versions": {k: VERSIONS[k] for k in ("grade", "rewrite", "answer")},
        "base_url": pipeline.generator.base_url,
    }
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    config = out / "config.json"
    if config.exists() and json.loads(config.read_text()) != meta:
        raise ValueError("Benchmark settings changed. Use a new directory.")
    config.write_text(json.dumps(meta, indent=2))
    print(meta, len(dev), flush=True)
    _ = pipeline.agent_graph
    await pipeline.search("Прогрев поиска", tenant)
    slots = asyncio.Semaphore(meta["workers"])

    async def pair(i, row):
        async with slots:
            for agent in (bool(i % 2), not bool(i % 2)):
                mode = "agent" if agent else "rag"
                path = out / f"{row['id']}-{mode}.json"
                if path.exists():
                    continue
                for retry in range(3):
                    try:
                        result = await measure(pipeline, row["question"], tenant, agent)
                        break
                    except LLMProviderError as exc:
                        print(row["id"], mode, str(exc), flush=True)
                        if retry == 2 or any(
                            f"HTTP {code}" in str(exc) for code in (401, 402, 429)
                        ):
                            raise
                        await asyncio.sleep(15 * (retry + 1))
                result.update(id=row["id"], mode=mode, retries=retry)
                path.write_text(json.dumps(result, ensure_ascii=False))
                print(row["id"], mode, round(result["seconds"], 2), result["rewrites"], flush=True)

    async with asyncio.TaskGroup() as group:
        for i, row in enumerate(dev):
            group.create_task(pair(i, row))


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    try:
        parser.add_argument("--workers", type=int, default=2)
        args = parser.parse_args()
        if args.workers < 1:
            parser.error("--workers must be positive")
        await run(args.out, args.workers)
    finally:
        await close_qdrant()


if __name__ == "__main__":
    asyncio.run(main())

"""Trace three live questions against the configured evaluation tenant."""

import asyncio
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eka.agent import build_graph  # noqa: E402
from eka.config import settings  # noqa: E402
from eka.core.indexing.vector_store import close_qdrant  # noqa: E402
from eka.core.rag.pipeline import RAGQueryPipeline  # noqa: E402
from eval.env import load_eval_env  # noqa: E402

QUESTIONS = (
    "Что подставляется в поля правой таблицы при LEFT JOIN, если совпадения нет?",
    "Кто принимает итоговое решение по спорному эпизоду, если команды не смогли договориться?",
    "Сколько бассейнов в отеле «Лунный маяк» на Марсе?",
)


async def main():
    load_eval_env(ROOT / ".env")
    print(f"Agent: {settings.LLM_PROVIDER} / {settings.LLM_MODEL}", flush=True)
    settings.QDRANT_URL = os.getenv("EVAL_QDRANT_URL", "http://localhost:6333")
    mapping = json.loads((ROOT / "eval/data/document_ids.json").read_text(encoding="utf-8"))
    graph = build_graph(RAGQueryPipeline())
    try:
        for question in QUESTIONS:
            print(question, flush=True)
            inputs = {"question": question, "tenant_id": mapping["tenant_id"]}
            async for update in graph.astream(inputs, stream_mode="updates"):
                for node, changes in update.items():
                    print(node, {k: v for k, v in changes.items() if k != "chunks"}, flush=True)
    finally:
        await close_qdrant()


if __name__ == "__main__":
    asyncio.run(main())

import uuid
from unittest.mock import AsyncMock, Mock

import pytest

from eka.core.rag.retriever import RetrievedChunk
from eval.metrics import reciprocal_rank
from eval.run_retrieval import run, summarize


@pytest.mark.asyncio
async def test_run_matches_normalized_evidence_in_parent_and_tracks_document_hit():
    tenant_id = uuid.uuid4()
    document_id = uuid.uuid4()
    chunk = RetrievedChunk(
        chunk_id="chunk-1",
        document_id=document_id,
        tenant_id=tenant_id,
        text="A different child chunk",
        score=0.8,
        parent_text="Context with NEED   MATCH in the parent.",
    )
    retriever = Mock()
    retriever.retrieve = AsyncMock(return_value=[chunk])
    dataset = [
        {
            "id": "q1",
            "split": "dev",
            "question": "Where is it?",
            "source": "source.pdf",
            "evidence": "Need Match",
            "answerable": True,
        },
        {
            "id": "q2",
            "split": "dev",
            "question": "Unanswerable",
            "source": None,
            "evidence": None,
            "answerable": False,
        },
    ]

    records = await run(
        retriever,
        dataset,
        tenant_id,
        {"source.pdf": str(document_id)},
        "dense",
    )

    assert records == [{"id": "q1", "split": "dev", "flags": [True], "document_flags": [True]}]
    retriever.retrieve.assert_awaited_once_with("Where is it?", tenant_id, mode="dense")
    metrics = summarize(records, (5, 10))
    assert metrics["chunk"]["hit@5"] == 1
    assert metrics["document"]["hit@10"] == 1
    assert metrics["mrr"] == reciprocal_rank([True])

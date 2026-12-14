from contextlib import nullcontext
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from eka.core.indexing.pipeline import BATCH_SIZE, IndexingPipeline
from eka.db.models import Document, DocumentStatus
from eka.schemas.document import DocumentResponse
from eka.tasks.indexing import _update_status


def test_document_response_exposes_persisted_indexing_error():
    now = datetime.now(UTC)
    document = Document(
        id=uuid4(),
        tenant_id=uuid4(),
        title="Failed PDF",
        source_type="pdf",
        status=DocumentStatus.failed,
        chunk_count=None,
        created_at=now,
        updated_at=now,
        indexed_at=None,
        metadata_={"custom": "preserved"},
    )
    session = MagicMock()
    session.scalar.return_value = document

    with patch("eka.tasks.indexing.get_sync_db_session", return_value=nullcontext(session)):
        _update_status(
            document.id,
            DocumentStatus.failed,
            tenant_id=document.tenant_id,
            indexing_stage="failed",
            attempt=4,
            error="ONNX model file is missing",
        )

    response = DocumentResponse.model_validate(document)

    assert response.indexing_progress.stage == "failed"
    assert response.indexing_progress.attempt == 4
    assert response.indexing_progress.error == "ONNX model file is missing"
    assert response.indexing_progress.updated_at is not None
    assert document.metadata_["custom"] == "preserved"


def test_document_response_falls_back_to_legacy_failure_metadata():
    now = datetime.now(UTC)
    document = Document(
        id=uuid4(),
        tenant_id=uuid4(),
        title="Previously failed PDF",
        source_type="pdf",
        status=DocumentStatus.failed,
        chunk_count=None,
        created_at=now,
        updated_at=now,
        indexed_at=None,
        metadata_={"last_error": "Model file is missing"},
    )

    response = DocumentResponse.model_validate(document)

    assert response.indexing_progress.stage == "failed"
    assert response.indexing_progress.error == "Model file is missing"


@pytest.mark.asyncio
async def test_upsert_reports_progress_after_each_batch():
    pipeline = IndexingPipeline(collection="test")
    points = [MagicMock() for _ in range(BATCH_SIZE + 1)]
    qdrant = AsyncMock()
    progress = []

    with patch("eka.core.indexing.pipeline.get_qdrant", return_value=qdrant):
        await pipeline._upsert_batched(
            points,
            progress_callback=lambda stage, percent: progress.append((stage, percent)),
        )

    assert qdrant.upsert.await_count == 2
    assert progress == [("storing", 89), ("storing", 99)]

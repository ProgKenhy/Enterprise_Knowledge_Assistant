import asyncio
import logging
from datetime import UTC, datetime
from uuid import UUID

from celery import Task
from sqlalchemy import select

from eka.config import get_settings
from eka.core.indexing.pipeline import IndexingPipeline
from eka.core.indexing.vector_store import (
    close_qdrant,
    ensure_qdrant_ready,
    reset_qdrant_for_task,
)
from eka.db.models import Document, DocumentStatus
from eka.deps import get_sync_db_session
from eka.tasks.celery_app import celery_app

logger = logging.getLogger(__name__)
settings = get_settings()


class IndexingTask(Task):
    _pipeline: IndexingPipeline | None = None

    @property
    def pipeline(self) -> IndexingPipeline:
        if self._pipeline is None:
            self._pipeline = IndexingPipeline(
                collection=settings.QDRANT_COLLECTION,
            )
        return self._pipeline


@celery_app.task(
    bind=True,
    base=IndexingTask,
    name="eka.tasks.indexing.index_document",
    max_retries=3,
    default_retry_delay=60,
    acks_late=True,
)
def index_document(
    self,
    document_id: str,
    tenant_id: str,
    file_path: str,
    source_type: str,
) -> dict:
    doc_uuid = UUID(document_id)
    tenant_uuid = UUID(tenant_id)

    attempt = self.request.retries + 1
    _update_status(
        doc_uuid,
        DocumentStatus.processing,
        tenant_id=tenant_uuid,
        expected_source=(file_path, source_type),
        indexing_stage="starting",
        progress_percent=0,
        attempt=attempt,
        clear_error=True,
    )

    try:

        def report_progress(stage: str, progress_percent: int) -> None:
            _update_status(
                doc_uuid,
                DocumentStatus.processing,
                tenant_id=tenant_uuid,
                indexing_stage=stage,
                progress_percent=progress_percent,
                attempt=attempt,
            )
            logger.info(
                "Document %s indexing progress: stage=%s progress=%d%% attempt=%d/%d",
                document_id,
                stage,
                progress_percent,
                attempt,
                self.max_retries + 1,
            )

        async def _run_indexing():
            # Сбрасываем клиент, чтобы он создался заново для этого loop
            reset_qdrant_for_task()

            try:
                await ensure_qdrant_ready()
                await self.pipeline.delete_document(doc_uuid, tenant_uuid)
                return await self.pipeline.run(
                    document_id=doc_uuid,
                    tenant_id=tenant_uuid,
                    file_path=file_path,
                    source_type=source_type,
                    progress_callback=report_progress,
                )
            finally:
                # Закрываем клиент ДО завершения asyncio.run()
                await close_qdrant()

        chunk_count = asyncio.run(_run_indexing())

        _update_status(
            doc_uuid,
            DocumentStatus.indexed,
            tenant_id=tenant_uuid,
            chunk_count=chunk_count,
            indexed_at=datetime.now(UTC),
            indexing_stage="completed",
            progress_percent=100,
            attempt=attempt,
            clear_error=True,
        )

        logger.info("Document %s indexed: %d chunks", document_id, chunk_count)
        return {"document_id": document_id, "chunk_count": chunk_count}

    except Exception as exc:
        cause = type(exc).__name__
        logger.error("Indexing failed: %s, attempt %d", cause, attempt)
        failure = RuntimeError(f"Indexing failed ({cause})")

        if self.request.retries < self.max_retries:
            _update_status(
                doc_uuid,
                DocumentStatus.pending,
                tenant_id=tenant_uuid,
                indexing_stage="retry_wait",
                attempt=attempt,
                error=str(failure),
            )
            raise self.retry(
                exc=failure, countdown=60 * 2**self.request.retries, throw=False
            ) from None

        _update_status(
            doc_uuid,
            DocumentStatus.failed,
            tenant_id=tenant_uuid,
            indexing_stage="failed",
            attempt=attempt,
            error=str(failure),
        )
        raise failure from None


def _update_status(
    document_id: UUID,
    status: DocumentStatus,
    *,
    tenant_id: UUID,
    expected_source: tuple[str, str] | None = None,
    chunk_count: int | None = None,
    indexed_at: datetime | None = None,
    indexing_stage: str | None = None,
    progress_percent: int | None = None,
    attempt: int | None = None,
    error: str | None = None,
    clear_error: bool = False,
):
    if not isinstance(tenant_id, UUID):
        raise ValueError("tenant_id is required")
    with get_sync_db_session() as session:
        doc = session.scalar(
            select(Document)
            .where(Document.id == document_id, Document.tenant_id == tenant_id)
            .with_for_update()
        )
        if not doc or (
            expected_source is not None and (doc.file_path, doc.source_type) != expected_source
        ):
            raise ValueError("Indexing source does not match document")

        doc.status = status

        if chunk_count is not None:
            doc.chunk_count = chunk_count
        if indexed_at is not None:
            doc.indexed_at = indexed_at

        progress = dict(doc.indexing_progress)
        if indexing_stage is not None:
            progress["stage"] = indexing_stage
        if progress_percent is not None:
            progress["progress_percent"] = progress_percent
        if attempt is not None:
            progress["attempt"] = attempt
        if error is not None:
            error = error[:1000]
            progress["error"] = error
            doc.metadata_["last_error"] = error
        elif clear_error:
            progress.pop("error", None)
            doc.metadata_.pop("last_error", None)

        progress["updated_at"] = datetime.now(UTC).isoformat()
        doc.metadata_ = {**doc.metadata_, "indexing_progress": progress}

        session.commit()

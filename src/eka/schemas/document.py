from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from eka.db.models import DocumentStatus

# Форматы, которые принимает система
ALLOWED_CONTENT_TYPES = {
    "application/pdf": "pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
    "text/html": "html",
    "text/markdown": "markdown",
    "text/plain": "markdown",
}
ALLOWED_EXTENSIONS = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".html": "html",
    ".htm": "html",
    ".md": "markdown",
    ".txt": "markdown",
}
MAX_FILE_SIZE_MB = 50


class DocumentResponse(BaseModel):
    """Возвращается клиенту. Никогда не содержит file_path (внутренний путь)."""

    model_config = ConfigDict(from_attributes=True)

    class IndexingProgress(BaseModel):
        stage: str = "queued"
        progress_percent: int = Field(default=0, ge=0, le=100)
        attempt: int = 0
        error: str | None = None
        updated_at: datetime | None = None

    id: UUID
    tenant_id: UUID
    title: str
    source_type: str
    status: DocumentStatus
    chunk_count: int | None
    created_at: datetime
    updated_at: datetime
    indexed_at: datetime | None
    indexing_progress: IndexingProgress = Field(default_factory=IndexingProgress)


class DocumentListResponse(BaseModel):
    """Список документов с пагинацией."""

    items: list[DocumentResponse]
    total: int
    limit: int
    offset: int

from pathlib import Path

import pytest

from eka.config import settings
from eka.services import document


@pytest.mark.parametrize(
    ("filename", "content", "mime", "status"),
    [
        ("sample.bin", b"%PDF-1.7", "application/pdf", 415),
        ("sample.pdf", b"sample", "application/pdf", 415),
        ("sample.pdf", b"%PDF-1.7", "text/plain", 415),
        ("sample.docx", b"PK\x03\x04", "application/octet-stream", 415),
        ("sample.md", b"sample\x00", "text/markdown", 415),
        ("sample.txt", b"\xff", "text/plain", 415),
        ("sample.html", b" ", "text/html", 415),
        ("sample.txt", b"a" * (1024**2 + 1), "text/plain", 413),
    ],
)
async def test_invalid_upload_is_not_queued_or_retained(
    client, admin_headers, mock_celery_tasks, monkeypatch, filename, content, mime, status
):
    monkeypatch.setattr(document, "MAX_FILE_SIZE_MB", 1)
    result = await client.post(
        "/api/v1/documents",
        headers=admin_headers,
        files={"file": (filename, content, mime)},
        data={"title": "sample"},
    )
    assert result.status_code == status
    mock_celery_tasks.assert_not_called()
    assert not any(p.is_file() for p in Path(settings.UPLOAD_DIR).rglob("*"))
    assert (await client.get("/api/v1/documents", headers=admin_headers)).json()["total"] == 0

import asyncio
import hashlib
import re
from pathlib import Path
from uuid import UUID
from zipfile import BadZipFile, ZipFile

import aiofiles
from fastapi import HTTPException, UploadFile, status

from eka.config import get_settings
from eka.schemas.document import ALLOWED_CONTENT_TYPES, ALLOWED_EXTENSIONS, MAX_FILE_SIZE_MB

settings = get_settings()


def _get_upload_dir(tenant_id: UUID) -> Path:
    """
    Каждый тенант хранит файлы в отдельной папке.
    Изоляция на уровне файловой системы + нет коллизий имён.
    """
    upload_dir = Path(settings.UPLOAD_DIR) / str(tenant_id)
    upload_dir.mkdir(parents=True, exist_ok=True)
    return upload_dir


def _validate_file(file: UploadFile) -> str:
    source = ALLOWED_EXTENSIONS.get(Path(file.filename or "").suffix.lower())
    mime = (file.content_type or "").partition(";")[0].strip().lower()
    if not source or (
        mime not in {"", "application/octet-stream"} and ALLOWED_CONTENT_TYPES.get(mime) != source
    ):
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Unsupported file type")
    return source


def _matches_content(path: Path, source: str) -> bool:
    with path.open("rb") as data:
        header = data.read(16)
    if source == "pdf":
        return bool(re.match(rb"%PDF-[12]\.\d\b", header))
    if source == "docx":
        if not header.startswith(b"PK\x03\x04"):
            return False
        try:
            with ZipFile(path) as archive:
                if (
                    sum(entry.file_size for entry in archive.infolist())
                    > MAX_FILE_SIZE_MB * 1024**2
                ):
                    raise HTTPException(413, "Expanded document exceeds size limit")
                return {"[Content_Types].xml", "word/document.xml"} <= set(archive.namelist())
        except (BadZipFile, UnicodeError):
            return False

    # Text formats have no universal magic bytes. Decode the entire stream.
    if header.startswith((b"%PDF-", b"PK\x03\x04")):
        return False
    found = False
    try:
        with path.open(encoding="utf-8-sig") as text:
            while block := text.read(65536):
                if "\x00" in block:
                    return False
                if not found and block.strip():
                    if source == "html" and not block.lstrip().startswith("<"):
                        return False
                    found = True
    except UnicodeError:
        return False
    return found


async def _save_file_and_hash(file: UploadFile, dest_path: Path, source: str) -> tuple[str, int]:
    hasher = hashlib.sha256()
    total_size = 0
    try:
        async with aiofiles.open(dest_path, "wb") as target:
            while chunk := await file.read(1024 * 1024):
                total_size += len(chunk)
                if total_size > MAX_FILE_SIZE_MB * 1024**2:
                    raise HTTPException(413, f"File exceeds {MAX_FILE_SIZE_MB}MB limit")
                hasher.update(chunk)
                await target.write(chunk)
        if not await asyncio.to_thread(_matches_content, dest_path, source):
            raise HTTPException(415, "Content does not match document type")
        return hasher.hexdigest(), total_size
    except (Exception, asyncio.CancelledError):
        dest_path.unlink(missing_ok=True)
        raise

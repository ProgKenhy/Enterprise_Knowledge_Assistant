#!/usr/bin/env python3
"""Upload eval/corpus files to a confirmed test tenant and save their document IDs."""

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

ROOT = Path(__file__).resolve().parents[2]
CORPUS_DIR = ROOT / "eval" / "corpus"
DEFAULT_MAPPING = ROOT / "eval" / "data" / "document_ids.json"
SUPPORTED_SUFFIXES = {".pdf", ".docx", ".html", ".htm", ".md", ".txt"}
CONTENT_TYPES = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".html": "text/html",
    ".htm": "text/html",
    ".md": "text/markdown",
    ".txt": "text/plain",
}


def _api_root(base_url: str) -> str:
    root = base_url.rstrip("/")
    if root.endswith("/api/v1"):
        root = root[: -len("/api/v1")]
    parsed = urlparse(root)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("EVAL_API_BASE_URL must be an absolute HTTP(S) URL")
    return f"{root}/api/v1"


def _save_mapping(path: Path, tenant_id: str, documents: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(
        {"tenant_id": tenant_id, "documents": documents},
        ensure_ascii=False,
        indent=2,
    )
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            delete=False,
        ) as temp_file:
            temp_file.write(content + "\n")
            temp_path = Path(temp_file.name)
        os.replace(temp_path, path)
    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink()


def _read_mapping(path: Path) -> tuple[str | None, dict[str, str]]:
    if not path.exists():
        return None, {}

    data: Any = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    tenant_id = data.get("tenant_id")
    if tenant_id is not None and not isinstance(tenant_id, str):
        raise ValueError(f"{path} has an invalid tenant_id")
    documents = data.get("documents")
    if not isinstance(documents, dict) or not all(
        isinstance(name, str) and isinstance(document_id, str)
        for name, document_id in documents.items()
    ):
        raise ValueError(f"{path} has an invalid documents mapping")
    return tenant_id, documents


def _wait_for_indexing(
    api_root: str,
    headers: dict[str, str],
    document_ids: set[str],
    timeout: int = 900,
) -> None:
    pending = set(document_ids)
    deadline = time.monotonic() + timeout
    while pending:
        for document_id in tuple(pending):
            response = requests.get(
                f"{api_root}/documents/{document_id}",
                headers=headers,
                timeout=30,
            )
            response.raise_for_status()
            document: Any = response.json()
            status_value = document.get("status")
            if status_value == "indexed":
                pending.remove(document_id)
                print(f"Indexed: {document.get('title', document_id)}", flush=True)
            elif status_value == "failed":
                progress = document.get("indexing_progress") or {}
                error = progress.get("error") or "no error details"
                raise RuntimeError(f"Indexing failed for {document_id}: {error}")
        if pending:
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out waiting for {len(pending)} document(s) to finish indexing"
                )
            time.sleep(3)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=CORPUS_DIR)
    parser.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING)
    parser.add_argument(
        "--confirm-test-tenant",
        action="store_true",
        help="Confirm that the configured URL and account belong to a test tenant",
    )
    args = parser.parse_args()

    if not args.confirm_test_tenant:
        parser.error("refusing to upload without --confirm-test-tenant")

    base_url = os.environ.get("EVAL_API_BASE_URL", "")
    username = os.environ.get("EVAL_USERNAME", "")
    password = os.environ.get("EVAL_PASSWORD", "")
    expected_tenant_id = os.environ.get("EVAL_EXPECTED_TENANT_ID")
    missing = [
        name
        for name, value in (
            ("EVAL_API_BASE_URL", base_url),
            ("EVAL_USERNAME", username),
            ("EVAL_PASSWORD", password),
        )
        if not value
    ]
    if missing:
        parser.error(f"missing environment variable(s): {', '.join(missing)}")

    api_root = _api_root(base_url)
    response = requests.post(
        f"{api_root}/auth/token",
        data={"username": username, "password": password},
        timeout=30,
    )
    response.raise_for_status()
    access_token = response.json()["access_token"]
    headers = {"Authorization": f"Bearer {access_token}"}

    profile_response = requests.get(f"{api_root}/users/me", headers=headers, timeout=30)
    profile_response.raise_for_status()
    profile = profile_response.json()
    if profile.get("role") not in {"admin", "superadmin"}:
        raise ValueError("The authenticated account must have admin or superadmin role")

    mapping_tenant_id, documents = _read_mapping(args.mapping)
    tenant_id = expected_tenant_id or mapping_tenant_id
    if expected_tenant_id and mapping_tenant_id and expected_tenant_id != mapping_tenant_id:
        raise ValueError(f"{args.mapping} belongs to another tenant; choose a fresh --mapping path")

    files = sorted(
        (
            path
            for path in args.corpus.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
        ),
        key=lambda path: path.name.casefold(),
    )
    if not files:
        raise ValueError(f"No supported documents found in {args.corpus}")

    if documents:
        mapped_document_id = next(iter(documents.values()))
        verification_response = requests.get(
            f"{api_root}/documents/{mapped_document_id}",
            headers=headers,
            timeout=30,
        )
        verification_response.raise_for_status()
        actual_tenant_id = str(verification_response.json().get("tenant_id", ""))
        if not actual_tenant_id or (tenant_id is not None and actual_tenant_id != tenant_id):
            raise ValueError("The document mapping does not match the authenticated tenant")
        tenant_id = actual_tenant_id

    for path in files:
        if path.name in documents:
            print(f"Already mapped: {path.name} -> {documents[path.name]}")
            continue

        with path.open("rb") as file_handle:
            upload_response = requests.post(
                f"{api_root}/documents",
                headers=headers,
                data={"title": path.stem},
                files={
                    "file": (
                        path.name,
                        file_handle,
                        CONTENT_TYPES[path.suffix.lower()],
                    )
                },
                timeout=120,
            )
        upload_response.raise_for_status()
        document = upload_response.json()
        uploaded_tenant_id = str(document.get("tenant_id", ""))
        document_id = document.get("id")
        if not uploaded_tenant_id or not isinstance(document_id, str):
            raise ValueError(f"Unexpected upload response for {path.name}")
        if tenant_id is None:
            tenant_id = uploaded_tenant_id
        if uploaded_tenant_id != tenant_id:
            raise ValueError(f"Uploaded {path.name} to an unexpected tenant")

        documents[path.name] = document_id
        _save_mapping(args.mapping, tenant_id, documents)
        print(f"Uploaded: {path.name} -> {document_id}")

    if tenant_id is None:
        raise ValueError("No tenant ID was found from uploaded or mapped documents")
    _wait_for_indexing(api_root, headers, set(documents.values()))
    print(f"Saved {len(documents)} document IDs to {args.mapping}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except requests.RequestException as exc:
        print(f"Upload failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

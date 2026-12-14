from contextlib import nullcontext
from pathlib import Path
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from fastapi import HTTPException
from qdrant_client import AsyncQdrantClient, models

from eka.config import settings
from eka.core.indexing.pipeline import delete_document_vectors
from eka.core.rag.retriever import HybridRetriever
from eka.db.models import DocumentStatus, UserRole
from eka.repositories import document as repo
from eka.tasks import indexing
from tests.conftest import auth_headers, create_tenant, create_user


async def test_sql_document_scope_and_side_effects(client, db, tenant, admin_headers, monkeypatch):
    other = await create_tenant(db, "Second")
    admin = await create_user(db, other, "second@example.org", role=UserRole.superadmin)
    headers = auth_headers(admin)
    vectors = AsyncMock()
    monkeypatch.setattr(repo, "delete_document_vectors", vectors)
    # Identical bytes must deduplicate within a tenant only.
    for who, title in [(admin_headers, "First"), (headers, "Second")]:
        r = await client.post(
            "/api/v1/documents",
            headers=who,
            data={"title": title},
            files={"file": ("sample.txt", b"sample", "text/plain")},
        )
        assert r.status_code == 201
    own, total = await repo.get_documents(tenant.id, db)
    assert total == 1 and [d.title for d in own] == ["First"]
    doc = own[0]
    for operation in (repo.get_document_or_404, repo.delete_document, repo.queue_document_reindex):
        with pytest.raises(HTTPException) as exc:
            await operation(doc.id, other.id, db)
        assert exc.value.status_code == 404
    path = f"/api/v1/documents/{doc.id}"
    assert (await client.delete(path, headers=headers)).status_code == 404
    assert (await client.post(path + "/reindex", headers=headers)).status_code == 404
    assert (await client.get(path, headers=admin_headers)).status_code == 200
    vectors.assert_not_awaited()
    assert Path(doc.file_path).read_bytes() == b"sample"

    def check_worker(session):
        monkeypatch.setattr(indexing, "get_sync_db_session", lambda: nullcontext(session))
        for scope, source in [(other.id, doc.file_path), (tenant.id, "different.txt")]:
            with pytest.raises(ValueError, match="Indexing source"):
                indexing._update_status(
                    doc.id,
                    DocumentStatus.processing,
                    tenant_id=scope,
                    expected_source=(source, doc.source_type),
                )
        assert doc.status == DocumentStatus.pending

    await db.run_sync(check_worker)


async def test_sql_requires_scope_before_io():
    db = Mock()
    for operation in (
        repo.get_documents,
        repo.get_document_or_404,
        repo.delete_document,
        repo.queue_document_reindex,
        repo.upload_document,
    ):
        args = {} if operation is repo.get_documents else {"document_id": uuid4()}
        if operation is repo.upload_document:
            args = {"file": Mock(), "title": "sample"}
        with pytest.raises(ValueError, match="tenant_id"):
            await operation(**args, tenant_id=None, db=db)
        with pytest.raises(TypeError, match="tenant_id"):
            await operation(**args, db=db)
    assert not db.mock_calls


@pytest.mark.parametrize("branch", ["dense", "sparse", "hybrid"])
async def test_vector_scope_required_before_io(branch):
    retriever = HybridRetriever()
    client = AsyncMock()
    sparse = models.SparseVector(indices=[1], values=[1.0])
    if branch == "hybrid":
        search, args = retriever._parallel_search, (client, [1.0], sparse)
    else:
        search, args = (
            retriever._single_search,
            (client, [1.0] if branch == "dense" else sparse, branch),
        )
    with pytest.raises(TypeError, match="tenant_id"):
        await search(*args)
    for invalid in (None, "", models.Filter()):
        with pytest.raises(ValueError, match="tenant_id"):
            await search(*args, invalid)
    client.query_points.assert_not_called()


async def test_dense_and_sparse_apply_scope_in_local_qdrant(monkeypatch):
    client = AsyncQdrantClient(location=":memory:")
    collection = settings.QDRANT_COLLECTION
    dense = [1.0, 0.0]
    sparse = models.SparseVector(indices=[1], values=[1.0])
    tenants = [uuid4(), uuid4()]
    docs = [uuid4(), uuid4()]
    try:
        await client.create_collection(
            collection,
            vectors_config={"dense": models.VectorParams(size=2, distance=models.Distance.COSINE)},
            sparse_vectors_config={"sparse": models.SparseVectorParams()},
        )
        await client.upsert(
            collection,
            points=[
                models.PointStruct(
                    id=i,
                    vector={"dense": dense, "sparse": sparse},
                    payload={"tenant_id": str(t), "document_id": str(docs[i])},
                )
                for i, t in enumerate(tenants)
            ],
        )
        retriever = HybridRetriever()
        for i, tenant in enumerate(tenants):
            branches = await retriever._parallel_search(client, dense, sparse, tenant)
            assert [[p.id for p in points] for points in branches] == [[i], [i]]
            assert await retriever._parallel_search(
                client, dense, sparse, tenant, [docs[1 - i]]
            ) == ([], [])
        monkeypatch.setattr("eka.core.indexing.pipeline.get_qdrant", lambda: client)
        await delete_document_vectors(collection, docs[0], tenants[1])
        assert (await client.count(collection)).count == 2
        await delete_document_vectors(collection, docs[0], tenants[0])
        remaining, _ = await client.scroll(collection)
        assert [p.id for p in remaining] == [1]
    finally:
        await client.close()


@pytest.mark.parametrize("branch", ["dense", "sparse"])
async def test_unscoped_payload_never_reaches_ranking(branch):
    client = AsyncMock()
    client.query_points.return_value.points = [Mock(payload={"tenant_id": str(uuid4())})]
    with pytest.raises(ValueError, match="Unexpected tenant"):
        await HybridRetriever()._single_search(client, [1.0], branch, uuid4())

import inspect
import json
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from eka.agent.tools import AgentTools
from eka.config import settings
from eka.core.rag.pipeline import RAGQueryPipeline
from eka.db.models import UserRole
from eka.deps import get_rag_pipeline
from eka.main import app
from eka.services.confirmation import pending_key
from tests.conftest import auth_headers, create_tenant, create_user

CONFIRM = "/api/v1/agent/confirm"
CHAT = "/api/v1/agent/chat"


@pytest.fixture
def pipeline(monkeypatch):
    monkeypatch.setattr(settings, "OPENAI_API_KEY", "dummy")
    pipeline = RAGQueryPipeline()
    pipeline.generator.complete = AsyncMock()
    pipeline.search = AsyncMock()
    app.dependency_overrides[get_rag_pipeline] = lambda: pipeline
    yield pipeline
    app.dependency_overrides.pop(get_rag_pipeline, None)


async def upload(client, headers, title):
    response = await client.post(
        "/api/v1/documents",
        files={"file": ("sample.txt", b"sample", "text/plain")},
        data={"title": title},
        headers=headers,
    )
    assert response.status_code == 201
    return response.json()["id"]


def test_tools_expose_only_business_arguments():
    assert list(inspect.signature(AgentTools.search_kb).parameters) == ["self", "query"]
    assert list(inspect.signature(AgentTools.list_documents).parameters) == ["self"]
    assert list(inspect.signature(AgentTools.delete_document).parameters) == ["self", "doc_id"]


@pytest.mark.parametrize("stream", [False, True])
async def test_list_only_own_documents(client, db, admin_headers, pipeline, stream):
    other = await create_tenant(db, "Other")
    admin = await create_user(db, other, "other@example.com", role=UserRole.admin)
    await upload(client, auth_headers(admin), "Other tenant document")
    own = await upload(client, admin_headers, "Own document")
    pipeline.generator.complete.return_value = '{"action":"list_documents"}'
    response = await client.post(
        CHAT + ("/stream" if stream else ""),
        headers=admin_headers,
        params={"query": "Мои документы", "tenant_id": str(other.id)},
    )
    assert own in response.text and "Other tenant document" not in response.text
    if stream:
        assert "\ndata: Own document" in response.text
    pipeline.search.assert_not_awaited()


async def test_router_rejects_extra_arguments(client, regular_user, user_headers, pipeline):
    pipeline.search.return_value = []
    pipeline.generator.complete.side_effect = [
        json.dumps({"action": "delete_document", "tenant_id": str(uuid4())}),
        TimeoutError(),
    ]
    query = f"Удали документ {uuid4()}"
    response = await client.post(CHAT, headers=user_headers, params={"query": query})
    assert response.json()["answer"] == "В документах нет ответа"
    pipeline.search.assert_awaited_once_with(query, regular_user.tenant_id)


async def test_answer_without_retrieval(client, user_headers, pipeline):
    pipeline.generator.complete.return_value = '{"action":"answer"}'
    response = await client.post(CHAT, headers=user_headers, params={"query": "Привет"})
    assert "Могу найти" in response.json()["answer"]
    pipeline.search.assert_not_awaited()


async def test_delete_requires_same_user_and_tenant(
    client,
    db,
    tenant,
    admin_user,
    admin_headers,
    user_headers,
    pipeline,
    pending_redis,
    monkeypatch,
):
    qdrant = AsyncMock()
    monkeypatch.setattr("eka.core.indexing.pipeline.get_qdrant", lambda: qdrant)
    other = await create_tenant(db, "Other")
    outsider = await create_user(db, other, "other@example.com", role=UserRole.admin)
    colleague = await create_user(db, tenant, "peer@example.com", role=UserRole.admin)
    doc = await upload(client, admin_headers, "Отчёт")
    url = f"/api/v1/documents/{doc}"
    pipeline.generator.complete.return_value = '{"action":"delete_document"}'
    params = {"query": f"Удали документ {doc}"}
    assert (await client.post(CHAT, headers=user_headers, params=params)).status_code == 403
    assert (
        await client.post(CHAT, headers=auth_headers(outsider), params=params)
    ).status_code == 404
    response = await client.post(CHAT, headers=admin_headers, params=params)
    message = response.json()["answer"]
    assert "Подтвердите удаление" in message and doc in message
    token = response.json()["confirmation"]["token"]
    assert token not in message
    key = pending_key(admin_user, token)
    assert 0 < await pending_redis.ttl(key) <= 300
    assert json.loads(await pending_redis.get(key)) == {
        "tenant_id": str(admin_user.tenant_id),
        "user_id": str(admin_user.id),
        "doc_id": doc,
    }
    for user in [outsider, colleague]:
        r = await client.post(CONFIRM, headers=auth_headers(user), json={"token": token})
        assert r.status_code == 404
    assert (await client.get(url, headers=admin_headers)).status_code == 200
    qdrant.delete.assert_not_awaited()
    r = await client.post(CONFIRM, headers=admin_headers, json={"token": token})
    assert r.status_code == 204
    assert (await client.get(url, headers=admin_headers)).status_code == 404
    assert (
        await client.post(CONFIRM, headers=admin_headers, json={"token": token})
    ).status_code == 404
    qdrant.delete.assert_awaited_once()
    conditions = qdrant.delete.await_args.kwargs["points_selector"].filter.must
    assert {c.key: c.match.value for c in conditions} == {
        "tenant_id": str(admin_user.tenant_id),
        "document_id": doc,
    }


async def test_expired_confirmation(client, admin_user, admin_headers, pending_redis):
    doc = await upload(client, admin_headers, "Отчёт")
    url = f"/api/v1/documents/{doc}"
    response = await client.delete(url, headers=admin_headers)
    token = response.json()["token"]
    await pending_redis.expire(pending_key(admin_user, token), 0)
    assert (
        await client.post(CONFIRM, headers=admin_headers, json={"token": token})
    ).status_code == 404
    assert (await client.get(url, headers=admin_headers)).status_code == 200


async def test_stream_confirmation_and_role_recheck(
    client, admin_user, admin_headers, pending_redis, pipeline, db
):
    doc = await upload(client, admin_headers, "Sample")
    pipeline.generator.complete.return_value = '{"action":"delete_document"}'
    response = await client.post(
        CHAT + "/stream", headers=admin_headers, params={"query": f"Удали документ {doc}"}
    )
    event = response.text.split("event: confirmation\ndata: ")[1].split("\n\n")[0]
    token = json.loads(event)["token"]
    assert response.text.endswith("data: [DONE]\n\n")
    assert response.text.count(token) == 1
    admin_user.role = UserRole.user
    await db.flush()
    result = await client.post(CONFIRM, headers=admin_headers, json={"token": token})
    assert result.status_code == 403
    assert (await client.get(f"/api/v1/documents/{doc}", headers=admin_headers)).status_code == 200


async def test_delete_requires_one_explicit_id(client, admin_headers, pipeline):
    pipeline.generator.complete.return_value = '{"action":"delete_document"}'
    for query in ("Удали отчёт", f"Удали {uuid4()} и {uuid4()}"):
        result = await client.post(CHAT, headers=admin_headers, params={"query": query})
        assert "Укажите UUID" in result.json()["answer"]
        assert "confirmation" not in result.json()

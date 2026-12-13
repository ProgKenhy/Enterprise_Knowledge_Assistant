from unittest.mock import AsyncMock, MagicMock, call
from uuid import uuid4

import pytest

from eka.config import settings
from eka.core.rag.generator import LLMProviderError, LLMProviderTimeoutError
from eka.core.rag.pipeline import RAGQueryPipeline
from eka.core.rag.retriever import RetrievedChunk
from eka.deps import get_rag_pipeline
from eka.main import app

from .conftest import auth_headers, create_tenant, create_user


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("scenario", ["rewrite", "refuse", "baseline"])
async def test_chat_agent_routes(client, regular_user, user_headers, monkeypatch, stream, scenario):
    monkeypatch.setattr(settings, "OPENAI_API_KEY", "dummy")
    pipeline = RAGQueryPipeline()
    app.dependency_overrides[get_rag_pipeline] = lambda: pipeline
    tenant = regular_user.tenant_id
    first = [RetrievedChunk("1", uuid4(), tenant, "Первый", 0.9)]
    second = [RetrievedChunk("2", uuid4(), tenant, "Второй", 0.8)]
    search = AsyncMock(side_effect=[first, second])
    monkeypatch.setattr(pipeline.retriever, "retrieve", search)
    no = '{"sufficient": false}'
    verdicts = {
        "rewrite": [no, "Уточнение", '{"sufficient": true}'],
        "refuse": [no, "Уточнение", no],
        "baseline": [],
    }
    replies = verdicts[scenario]
    if scenario != "baseline":
        replies.insert(0, '{"action":"search_kb"}')
    complete = AsyncMock(side_effect=replies)
    monkeypatch.setattr(pipeline.generator, "complete", complete)
    generate = AsyncMock(return_value="Ответ")
    monkeypatch.setattr(pipeline.generator, "generate", generate)

    async def tokens(query, chunks):
        yield "От"
        yield "вет"

    generate_stream = MagicMock(side_effect=tokens)
    monkeypatch.setattr(pipeline.generator, "generate_stream", generate_stream)
    path = "/api/v1/chat" if scenario == "baseline" else "/api/v1/agent/chat"
    response = await client.post(
        path + ("/stream" if stream else ""),
        params={"query": "Вопрос"},
        headers=user_headers,
    )
    assert response.status_code == 200
    queries = ["Вопрос"] if scenario == "baseline" else ["Вопрос", "Уточнение"]
    assert search.await_args_list == [call(q, tenant) for q in queries]
    assert complete.await_count == len(verdicts[scenario])
    refused = scenario == "refuse"
    if stream:
        body = "В документах нет ответа" if refused else "От\n\ndata: вет"
        assert response.text == f"data: {body}\n\ndata: [DONE]\n\n"
    else:
        assert response.json() == {
            "query": "Вопрос",
            "answer": "В документах нет ответа" if refused else "Ответ",
        }
    expected = first if scenario == "baseline" else second
    assert generate.await_args_list == ([] if stream or refused else [call("Вопрос", expected)])
    assert generate_stream.call_args_list == (
        [] if not stream or refused else [call("Вопрос", expected)]
    )


@pytest.mark.asyncio
async def test_chat_endpoint_success(client, regular_user, user_headers):
    mock_pipeline = AsyncMock()
    mock_pipeline.chat.return_value = "Mocked RAG Answer"

    app.dependency_overrides[get_rag_pipeline] = lambda: mock_pipeline

    response = await client.post(
        "/api/v1/chat",
        params={"query": "Как дела?"},
        headers=user_headers,
    )

    assert response.status_code == 200

    data = response.json()
    assert data["answer"] == "Mocked RAG Answer"

    mock_pipeline.chat.assert_called_once_with(
        query="Как дела?",
        tenant_id=regular_user.tenant_id,
        agent=False,
        context=None,
    )


@pytest.mark.asyncio
async def test_chat_stream_endpoint_sse_format(client, user_headers):
    mock_pipeline = MagicMock()

    async def mock_stream(*args, **kwargs):
        yield "Токен "
        yield "1"

    mock_pipeline.chat_stream = mock_stream

    app.dependency_overrides[get_rag_pipeline] = lambda: mock_pipeline

    response = await client.post(
        "/api/v1/chat/stream",
        params={"query": "Stream test"},
        headers=user_headers,
    )

    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]

    content = response.text

    assert "data: Токен \n\n" in content
    assert "data: 1\n\n" in content
    assert "data: [DONE]\n\n" in content


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "status_code"),
    [(LLMProviderError("provider failed"), 502), (LLMProviderTimeoutError("timeout"), 504)],
)
async def test_chat_endpoint_maps_provider_errors(client, user_headers, error, status_code):
    mock_pipeline = AsyncMock()
    mock_pipeline.chat.side_effect = error
    app.dependency_overrides[get_rag_pipeline] = lambda: mock_pipeline

    response = await client.post(
        "/api/v1/chat",
        params={"query": "Вопрос"},
        headers=user_headers,
    )

    assert response.status_code == status_code


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "error_code"),
    [
        (LLMProviderError("provider failed"), "llm_provider_error"),
        (LLMProviderTimeoutError("timeout"), "llm_timeout"),
    ],
)
async def test_chat_stream_emits_provider_error_event(client, user_headers, error, error_code):
    mock_pipeline = MagicMock()

    async def failing_stream(*args, **kwargs):
        raise error
        yield  # Make this an async generator.

    mock_pipeline.chat_stream = failing_stream
    app.dependency_overrides[get_rag_pipeline] = lambda: mock_pipeline

    response = await client.post(
        "/api/v1/chat/stream",
        params={"query": "Вопрос"},
        headers=user_headers,
    )

    assert response.status_code == 200
    assert "event: error" in response.text
    assert f'"code": "{error_code}"' in response.text
    assert "data: [DONE]" not in response.text


@pytest.mark.asyncio
async def test_chat_endpoint_strict_tenant_isolation(
    client,
    db,
    regular_user,
):
    tenant_b = await create_tenant(db, name="Competitor Corp")
    await create_user(db, tenant_b, email="spy@competitor.com")

    mock_pipeline = AsyncMock()
    mock_pipeline.chat.return_value = "Secret data"

    app.dependency_overrides[get_rag_pipeline] = lambda: mock_pipeline

    response = await client.post(
        "/api/v1/chat",
        params={"query": "Give me secrets"},
        headers=auth_headers(regular_user),
    )

    assert response.status_code == 200

    call_kwargs = mock_pipeline.chat.call_args.kwargs

    assert call_kwargs["tenant_id"] == regular_user.tenant_id
    assert call_kwargs["tenant_id"] != tenant_b.id


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("agent", [False, True])
async def test_chat_mode_selected_by_path(client, user_headers, regular_user, stream, agent):
    pipeline = MagicMock()
    pipeline.chat = AsyncMock(return_value="Ответ")

    async def tokens(**kwargs):
        yield "Ответ"

    pipeline.chat_stream.side_effect = tokens
    app.dependency_overrides[get_rag_pipeline] = lambda: pipeline
    path = "/api/v1/agent/chat" if agent else "/api/v1/chat"
    path += "/stream" if stream else ""
    params = app.openapi()["paths"][path]["post"]["parameters"]
    assert "agent" not in {p["name"] for p in params}
    response = await client.post(
        path, params={"query": "Вопрос", "agent": not agent}, headers=user_headers
    )
    assert response.status_code == 200
    assert "Ответ" in response.text
    kwargs = (pipeline.chat_stream if stream else pipeline.chat).call_args.kwargs
    assert kwargs["agent"] is agent
    assert kwargs["tenant_id"] == regular_user.tenant_id
    if agent:
        assert kwargs["context"].user.id == regular_user.id
    else:
        assert kwargs["context"] is None

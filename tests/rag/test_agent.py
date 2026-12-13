import asyncio
from unittest.mock import AsyncMock, Mock, call
from uuid import uuid4

import pytest

from eka.agent import build_graph
from eka.config import settings
from eka.core.indexing import vector_store
from eka.core.rag.generator import LLMProviderTimeoutError
from eka.core.rag.pipeline import RAGQueryPipeline
from eka.core.rag.retriever import RetrievedChunk


@pytest.fixture
def pipeline(monkeypatch):
    monkeypatch.setattr(settings, "OPENAI_API_KEY", "dummy")
    return RAGQueryPipeline()


def test_invoke_matches_pipeline_chat(pipeline, monkeypatch):
    tenant = uuid4()
    question = "Как оформить отпуск?"
    chunks = [RetrievedChunk("1", uuid4(), tenant, "Подайте заявление.", 0.9)]
    retrieve = AsyncMock(return_value=chunks)
    generate = Mock(return_value="Нужно подать заявление.")
    monkeypatch.setattr(pipeline.retriever, "retrieve", retrieve)
    monkeypatch.setattr(pipeline.generator, "_sync_generate", generate)
    monkeypatch.setattr(
        pipeline.generator, "complete", AsyncMock(return_value='{"sufficient": true}')
    )
    clients = [AsyncMock(), AsyncMock()]
    monkeypatch.setattr(vector_store, "_create_client", Mock(side_effect=clients))

    expected = asyncio.run(pipeline.chat(question, tenant))
    graph = build_graph(pipeline)
    for client in clients:
        result = graph.invoke({"tenant_id": str(tenant), "question": question})
        assert result["answer"] == expected
        assert result["chunks"] == chunks
        assert result["attempts"] == 0
        assert result["sufficient"] is True
        client.close.assert_awaited_once()

    assert retrieve.await_args_list == [call(question, tenant)] * 3
    assert generate.call_args_list == [call(question, chunks)] * 3


async def test_rewrite_preserves_tenant_and_original_question(pipeline, monkeypatch):
    tenant = uuid4()
    chunks = [RetrievedChunk("2", uuid4(), tenant, "Подайте заявление.", 0.9)]
    retrieve = AsyncMock(side_effect=[[], chunks])
    generate = AsyncMock(return_value="Ответ")
    complete = AsyncMock(side_effect=["новый запрос", '{"sufficient": true}'])
    monkeypatch.setattr(pipeline.generator, "complete", complete)
    monkeypatch.setattr(pipeline.retriever, "retrieve", retrieve)
    monkeypatch.setattr(pipeline.generator, "generate", generate)
    result = await build_graph(pipeline).ainvoke(
        {"tenant_id": str(tenant), "question": "Как оформить отпуск?", "query": "заявление"}
    )
    assert retrieve.await_args_list == [call("заявление", tenant), call("новый запрос", tenant)]
    generate.assert_awaited_once_with("Как оформить отпуск?", chunks)
    assert result["attempts"] == 1
    assert result["answer"] == "Ответ"
    prompt = complete.await_args_list[-1].args[1]
    assert "Как оформить отпуск?" in prompt and chunks[0].text in prompt


@pytest.mark.parametrize(
    "grade", ['{"sufficient": false}', "invalid", '{"sufficient": "true"}', "[]"]
)
async def test_refuse_after_one_rewrite(pipeline, monkeypatch, grade):
    tenant = uuid4()
    chunks = [RetrievedChunk("1", uuid4(), tenant, "Текст", 0.8)]
    retrieve = AsyncMock(return_value=chunks)
    complete = AsyncMock(side_effect=[grade, "второй", grade])
    generate = AsyncMock()
    monkeypatch.setattr(pipeline, "search", retrieve)
    monkeypatch.setattr(pipeline.generator, "complete", complete)
    monkeypatch.setattr(pipeline.generator, "generate", generate)
    result = await build_graph(pipeline).ainvoke({"tenant_id": str(tenant), "question": "первый"})
    assert retrieve.await_args_list == [call(q, tenant) for q in ("первый", "второй")]
    assert result["attempts"] == 1
    assert result["answer"] == "В документах нет ответа"
    assert result["sufficient"] is False
    generate.assert_not_awaited()


@pytest.mark.parametrize(
    ("provider", "model"),
    [
        ("openai", "gpt-6-luna"),
        ("ollama", "qwen2.5:1.5b"),
        ("openrouter", "nvidia/nemotron-3.5-super-vl:free"),
    ],
)
async def test_last_retry_can_still_generate(pipeline, monkeypatch, provider, model):
    tenant = uuid4()
    chunks = [RetrievedChunk("1", uuid4(), tenant, "Текст", 0.8)]
    monkeypatch.setattr(pipeline, "search", AsyncMock(return_value=chunks))
    monkeypatch.setattr(settings, "LLM_PROVIDER", provider)
    monkeypatch.setattr(pipeline.generator, "model", model)
    monkeypatch.setattr(pipeline.generator, "base_url", "https://test.api/v1")
    complete = Mock(
        side_effect=[
            "invalid",
            "второй",
            '{"sufficient": true}',
            "Ответ",
        ]
    )
    monkeypatch.setattr(pipeline.generator, "_sync_complete", complete)
    result = await build_graph(pipeline).ainvoke({"tenant_id": str(tenant), "question": "первый"})
    assert result["answer"] == "Ответ"
    assert result["attempts"] == 1
    assert pipeline.search.await_count == 2
    for index, request in enumerate(complete.call_args_list):
        assert ("response_format" in request.args[0]) == (index in (0, 2))


@pytest.mark.parametrize("stage", ["grade", "rewrite", "generate"])
async def test_timeout_goes_directly_to_refuse(pipeline, monkeypatch, stage):
    tenant = uuid4()
    chunks = [RetrievedChunk("1", uuid4(), tenant, "Текст", 0.8)]
    monkeypatch.setattr(pipeline, "search", AsyncMock(return_value=chunks))
    replies = {
        "grade": [LLMProviderTimeoutError()],
        "rewrite": ['{"sufficient": false}', TimeoutError()],
        "generate": ['{"sufficient": true}'],
    }
    monkeypatch.setattr(pipeline.generator, "complete", AsyncMock(side_effect=replies[stage]))
    monkeypatch.setattr(
        pipeline.generator, "generate", AsyncMock(side_effect=LLMProviderTimeoutError)
    )
    inputs = {"tenant_id": str(tenant), "question": "Вопрос"}
    updates = [u async for u in build_graph(pipeline).astream(inputs, stream_mode="updates")]
    assert list(updates[-2]) == [stage]
    assert updates[-1] == {"refuse": {"answer": "В документах нет ответа"}}
    pipeline.search.assert_awaited_once()

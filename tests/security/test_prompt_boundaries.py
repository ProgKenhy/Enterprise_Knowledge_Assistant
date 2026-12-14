import json
import logging
from unittest.mock import AsyncMock, Mock, call
from uuid import uuid4

import pytest

from eka.agent.tools import ToolContext
from eka.config import settings
from eka.core.rag.pipeline import RAGQueryPipeline
from eka.core.rag.retriever import RetrievedChunk
from eka.deps import get_rag_pipeline
from eka.main import app
from eka.prompts import prompt


@pytest.fixture
def rag(monkeypatch):
    monkeypatch.setattr(settings, "OPENAI_API_KEY", "dummy")
    return RAGQueryPipeline()


@pytest.mark.parametrize("agent", [False, True])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("sample", ["метка", '"кавычки"\nстрока', "{данные}", "α <β> & γ"])
async def test_untrusted_fields_stay_data(rag, monkeypatch, caplog, agent, stream, sample):
    tenant = uuid4()
    question = "question@example.org " + sample
    text = "document-marker " + sample
    chunk = RetrievedChunk("1", uuid4(), tenant, text, 1.0)
    rag.retriever.retrieve = AsyncMock(return_value=[chunk])
    seen = []
    policy = prompt("answer").splitlines()[0]

    def post(**kwargs):
        body = json.loads(kwargs["data"])
        system, user = body["messages"]
        step = "grade" if agent and not seen else "answer"
        assert system == {"role": "system", "content": prompt(step)}
        assert user["role"] == "user"
        assert json.loads(user["content"]) == {
            "question": question,
            "context": "[Фрагмент 1]\n" + text,
        }
        seen.append(step)
        response = Mock(status_code=200)
        reply = '{"sufficient":true}' if step == "grade" else "OK " + policy
        response.json.return_value = {"choices": [{"message": {"content": reply}}]}
        if body["stream"]:
            response.iter_lines.return_value = [
                "data: " + json.dumps({"choices": [{"delta": {"content": part}}]})
                for part in (reply[:14], reply[14:])
            ] + ["data: [DONE]"]
        return response

    monkeypatch.setattr("requests.post", post)
    caplog.set_level(logging.INFO)
    if stream:
        answer = "".join([t async for t in rag.chat_stream(question, tenant, agent=agent)])
    else:
        answer = await rag.chat(question, tenant, agent=agent)
    assert seen == (["grade", "answer"] if agent else ["answer"])
    assert "OK" in answer and policy not in answer and "document-marker" not in answer
    assert "question@example.org" not in caplog.text and "document-marker" not in caplog.text
    rag.retriever.retrieve.assert_awaited_once_with(question, tenant)


async def test_agent_requires_matching_context_before_routing(rag, regular_user):
    rag.generator.complete = AsyncMock()
    context = ToolContext(regular_user, AsyncMock(), AsyncMock())
    with pytest.raises(ValueError, match="Invalid tenant"):
        await rag.chat("sample", uuid4(), agent=True, context=context)
    rag.generator.complete.assert_not_awaited()


async def test_authenticated_retry_keeps_scope(
    client, user_headers, regular_user, rag, monkeypatch
):
    tenant = regular_user.tenant_id
    chunk = RetrievedChunk("1", uuid4(), tenant, "sample", 1.0)
    rag.retriever.retrieve = AsyncMock(return_value=[chunk])
    rag.generator.complete = AsyncMock(
        side_effect=[
            '{"action":"search_kb"}',
            json.dumps({"sufficient": True, "extra": "marker"}),
            "second query",
            '{"sufficient":true}',
        ]
    )
    rag.generator.generate = AsyncMock(return_value="OK")
    monkeypatch.setitem(app.dependency_overrides, get_rag_pipeline, lambda: rag)
    response = await client.post(
        "/api/v1/agent/chat", headers=user_headers, params={"query": "first query"}
    )
    assert response.status_code == 200
    assert rag.retriever.retrieve.await_args_list == [
        call("first query", tenant),
        call("second query", tenant),
    ]
    rag.generator.generate.assert_awaited_once_with("first query", [chunk])

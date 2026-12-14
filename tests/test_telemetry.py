import json
import logging
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
import requests
from prometheus_client import REGISTRY

from eka import telemetry as tm
from eka.config import settings
from eka.core.rag.pipeline import RAGQueryPipeline
from eka.core.rag.retriever import RetrievedChunk
from eka.deps import get_rag_pipeline
from eka.main import app


def sample(name, **labels):
    return REGISTRY.get_sample_value("eka_" + name, labels) or 0


@pytest.fixture
def pipeline(monkeypatch, regular_user):
    monkeypatch.setattr(settings, "OPENAI_API_KEY", "private-key-fixture")
    pipeline = RAGQueryPipeline()
    pipeline.retriever.retrieve = AsyncMock(
        return_value=[
            RetrievedChunk("1", uuid4(), regular_user.tenant_id, "private-document-fixture", 0.9)
        ]
    )
    app.dependency_overrides[get_rag_pipeline] = lambda: pipeline
    return pipeline


@pytest.mark.parametrize("stream", [False, True])
async def test_chat_usage_once_and_safe_trace(
    client, user_headers, pipeline, monkeypatch, stream, caplog
):
    caplog.set_level(logging.INFO, logger=tm.log.name)
    response = Mock(status_code=200)
    usage = {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15, "cost_tokens": 19}
    response.json.return_value = {"choices": [{"message": {"content": "yes"}}], "usage": usage}
    response.iter_lines.return_value = [
        b'data: {"choices":[{"delta":{"content":"yes"}}]}',
        b"data: " + json.dumps({"usage": usage, "choices": []}).encode(),
        b"data: " + json.dumps({"usage": usage, "choices": []}).encode(),
        b"data: [DONE]",
    ]
    monkeypatch.setattr(requests, "post", Mock(return_value=response))
    before = sample("llm_tokens_total", kind="prompt_tokens")
    cost = sample("llm_cost_tokens_total")
    ttft = sample("first_token_seconds_count")
    rate = sample("answer_tokens_per_second_count")
    r = await client.post(
        "/api/v1/chat" + ("/stream" if stream else ""),
        params={"query": "private-question-fixture"},
        headers=user_headers,
    )
    assert r.status_code == 200 and "yes" in r.text
    assert sample("llm_tokens_total", kind="prompt_tokens") == before + 12
    assert sample("llm_cost_tokens_total") == cost + 19
    assert sample("first_token_seconds_count") == ttft + int(stream)
    assert sample("answer_tokens_per_second_count") == rate + 1
    logs = [rec.getMessage() for rec in caplog.records if rec.name == tm.log.name]
    trace_id = r.headers["x-trace-id"]
    assert all(trace_id in line and "private-" not in line for line in logs)
    assert any("answer_v2" in line for line in logs)
    exported = (await client.get("/metrics")).text
    assert (
        "eka_retrieval_seconds_bucket" in exported and "eka_generation_seconds_bucket" in exported
    )
    assert "private-" not in exported and trace_id not in exported


@pytest.mark.parametrize("stage", ["retrieve", "generate", "stream"])
async def test_failures_separate_from_success(
    client, user_headers, pipeline, stage, monkeypatch, caplog
):
    failed = "retrieval_seconds_count" if stage == "retrieve" else "generation_seconds_count"
    labels = {} if stage == "retrieve" else {"step": "answer"}
    errors = sample(failed, status="error", **labels)
    success = sample(failed, status="ok", **labels)
    llm = sample("llm_errors_total", type="rate_limit")
    if stage == "retrieve":
        pipeline.retriever.retrieve.side_effect = RuntimeError("private-document-fixture")
    else:
        monkeypatch.setattr(
            requests,
            "post",
            Mock(return_value=Mock(status_code=429, text="private-document-fixture")),
        )
    r = await client.post(
        "/api/v1/chat" + ("/stream" if stage == "stream" else ""),
        params={"query": "test"},
        headers=user_headers,
    )
    assert r.status_code == {"retrieve": 500, "generate": 502, "stream": 200}[stage]
    if stage == "stream":
        assert "event: error" in r.text and "[DONE]" not in r.text
    assert sample(failed, status="error", **labels) == errors + 1
    assert sample(failed, status="ok", **labels) == success
    assert sample("llm_errors_total", type="rate_limit") == llm + int(stage != "retrieve")
    assert "private-document-fixture" not in caplog.text + r.text


async def test_timeout_refusal_is_not_success(client, user_headers, pipeline, monkeypatch):
    monkeypatch.setattr(requests, "post", Mock(side_effect=requests.Timeout()))
    before = sample("chat_seconds_count", mode="agent", outcome="timeout")
    missing = sample("llm_usage_total", coverage="missing")
    cost = sample("llm_cost_tokens_total")
    r = await client.post("/api/v1/agent/chat", params={"query": "test"}, headers=user_headers)
    assert r.status_code == 200 and r.json()["answer"] == "В документах нет ответа"
    assert sample("chat_seconds_count", mode="agent", outcome="timeout") == before + 1
    assert sample("llm_usage_total", coverage="missing") == missing + 1
    assert sample("llm_cost_tokens_total") == cost


def test_usage_never_estimates_or_trusts_non_numeric_fields():
    before = sample("llm_cost_tokens_total")
    tokens = sample("llm_tokens_total", kind="total_tokens")
    assert (
        tm.report_usage({"cost_tokens": -1, "prompt_tokens": True, "completion_tokens": "1"}) == {}
    )
    assert tm.report_usage({"total_tokens": 23, "cost_tokens": float("inf")}) == {
        "total_tokens": 23
    }
    assert sample("llm_tokens_total", kind="total_tokens") == tokens + 23
    assert sample("llm_cost_tokens_total") == before


def test_dev_snapshot_contains_only_aggregates(tmp_path):
    from eval.export_metrics import RESULTS, export

    output = tmp_path / "dev.prom"
    export(
        RESULTS / "retrieval/dev/hybrid_rerank.json",
        RESULTS / "answers/answer_v1/judged_dev.jsonl",
        RESULTS / "agent/dev_shupp.json",
        output,
    )
    data = output.read_text()
    assert 'eka_eval_score{metric="full_rate",run="agent"}' in data
    assert 'eka_eval_score{metric="hit5",run="retrieval"}' in data
    assert not any(
        key in data for key in ("tenant_id", "user_id", "context", "question", "trace_id")
    )


async def test_agent_spans_and_rewrite(client, user_headers, pipeline, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=tm.log.name)
    replies = [
        '{"action":"search_kb"}',
        '{"sufficient":false}',
        "private-rewrite-fixture",
        '{"sufficient":true}',
        "yes",
    ]

    def post(**kwargs):
        response = Mock(status_code=200)
        response.json.return_value = {"choices": [{"message": {"content": replies.pop(0)}}]}
        return response

    monkeypatch.setattr(requests, "post", post)
    before = sample("rewrites_total")
    r = await client.post("/api/v1/agent/chat", params={"query": "test"}, headers=user_headers)
    assert r.status_code == 200 and r.json()["answer"] == "yes"
    assert sample("rewrites_total") == before + 1
    spans = [
        json.loads(rec.getMessage().removeprefix("eka_trace "))
        for rec in caplog.records
        if rec.name == tm.log.name
    ]
    assert [s["step"] for s in spans] == [
        "router",
        "retrieve",
        "grade",
        "rewrite",
        "retrieve",
        "grade",
        "answer",
        "chat",
    ]
    assert {s["trace_id"] for s in spans} == {r.headers["x-trace-id"]}
    assert {s["prompt_version"] for s in spans if "prompt_version" in s} == {
        "router_v1",
        "grade_v2",
        "rewrite_v1",
        "answer_v2",
    }
    assert "private-" not in json.dumps(spans)


def test_no_throughput_without_completion_usage():
    before = sample("answer_tokens_per_second_count")
    with tm.llm_call("answer") as call:
        call["usage"] = {"prompt_tokens": 40}
    with tm.llm_call("grade") as call:
        call["usage"] = {"completion_tokens": 10}
    assert sample("answer_tokens_per_second_count") == before

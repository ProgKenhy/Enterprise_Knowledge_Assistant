"""Bounded Prometheus dimensions and request-local, content-free traces."""

import json
import logging
import math
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from time import perf_counter
from uuid import uuid4

from prometheus_client import Counter, Histogram

from eka.prompts import VERSIONS

log = logging.getLogger("uvicorn.error.eka")
SECONDS = (
    0.01,
    0.025,
    0.05,
    0.1,
    0.2,
    0.3,
    0.5,
    1,
    2,
    3,
    5,
    8,
    10,
    15,
    20,
    30,
    45,
    60,
    90,
    120,
    180,
    240,
    300,
    600,
    900,
)
RETRIEVAL = Histogram(
    "eka_retrieval_seconds",
    "Search including embeddings and reranking",
    ["status"],
    buckets=SECONDS,
)
RERANK = Histogram("eka_rerank_seconds", "Cross-encoder latency", ["status"], buckets=SECONDS)
GENERATION = Histogram(
    "eka_generation_seconds",
    "One provider call including full stream",
    ["step", "status"],
    buckets=SECONDS,
)
OUTPUT_RATE = Histogram(
    "eka_answer_tokens_per_second",
    "Reported completion tokens per wall second of a successful answer call",
    buckets=(0.5, 1, 2, 5, 10, 20, 40, 80, 160, 320, 640),
)
TTFT = Histogram("eka_first_token_seconds", "Provider SSE time to first text", buckets=SECONDS)
CHUNKS = Histogram(
    "eka_chunks_found",
    "Chunks returned per successful search",
    buckets=(0, 1, 2, 3, 5, 7, 10, 20, 50, 100),
)
BRANCH_ERRORS = Counter("eka_search_branch_errors_total", "Failed search branches", ["branch"])
LLM_ERRORS = Counter("eka_llm_errors_total", "Failed provider calls", ["type"])
CHAT = Histogram("eka_chat_seconds", "Chat pipeline latency", ["mode", "outcome"], buckets=SECONDS)
REWRITES = Counter("eka_rewrites_total", "Query rewrites attempted")
VERDICTS = Counter("eka_grades_total", "Context grading decisions", ["result"])
TOKENS = Counter("eka_llm_tokens_total", "Provider reported tokens", ["kind"])
COST = Counter("eka_llm_cost_tokens_total", "Provider billing units (cost_tokens)")
USAGE = Counter("eka_llm_usage_total", "Provider calls by available usage data", ["coverage"])

for status in ("ok", "error"):
    RETRIEVAL.labels(status)
    RERANK.labels(status)
    for step in ("router", "grade", "rewrite", "answer"):
        GENERATION.labels(step, status)
for branch in ("dense", "sparse"):
    BRANCH_ERRORS.labels(branch)
ERROR_KINDS = (
    "timeout",
    "network",
    "rate_limit",
    "http_4xx",
    "http_5xx",
    "invalid_response",
    "internal",
)
for kind in ERROR_KINDS:
    LLM_ERRORS.labels(kind)
for result in ("sufficient", "insufficient", "invalid", "empty"):
    VERDICTS.labels(result)
for mode in ("agent", "rag"):
    for outcome in ("answer", "refusal", "tool", "timeout", "error", "cancelled"):
        CHAT.labels(mode, outcome)
for coverage in ("missing", "tokens", "cost"):
    USAGE.labels(coverage)


@dataclass
class Trace:
    mode: str
    id: str = field(default_factory=lambda: uuid4().hex)
    started: float = field(default_factory=perf_counter)
    outcome: str = "answer"
    prefix: str = field(default="", repr=False)

    def text(self, value: str):
        # Retain only enough characters to recognize a split refusal in SSE.
        if len(self.prefix) < 64:
            self.prefix += value[: 64 - len(self.prefix)]
        if self.outcome == "answer" and self.prefix.strip().startswith("В документах нет ответа"):
            self.outcome = "refusal"


current: ContextVar[Trace | None] = ContextVar("eka_trace", default=None)


def span(step: str, started: float, status: str, **fields):
    trace = current.get()
    if trace is None:
        return
    log.info(
        "eka_trace %s",
        json.dumps(
            {
                "trace_id": trace.id,
                "mode": trace.mode,
                "step": step,
                "status": status,
                "offset_ms": round((started - trace.started) * 1000, 2),
                "duration_ms": round((perf_counter() - started) * 1000, 2),
                **({"prompt_version": VERSIONS[step]} if step in VERSIONS else {}),
                **fields,
            },
            separators=(",", ":"),
        ),
    )


@contextmanager
def chat_trace(trace: Trace):
    token = current.set(trace)
    trace.started = perf_counter()
    try:
        yield
    except Exception as exc:
        trace.outcome = "timeout" if getattr(exc, "kind", None) == "timeout" else "error"
        raise
    except BaseException:
        trace.outcome = "cancelled"
        raise
    finally:
        CHAT.labels(trace.mode, trace.outcome).observe(perf_counter() - trace.started)
        span("chat", trace.started, trace.outcome)
        current.reset(token)


@contextmanager
def stage(name: str, histogram):
    start = perf_counter()
    fields = {}
    status = "error"
    try:
        yield fields
        status = "ok"
    finally:
        histogram.labels(status).observe(perf_counter() - start)
        span(name, start, status, **fields)


def report_usage(usage):
    values = {}
    if isinstance(usage, dict):
        for key in ("prompt_tokens", "completion_tokens", "total_tokens", "cost_tokens"):
            n = usage.get(key)
            if type(n) in (float, int) and 0 <= n < 1e30 and math.isfinite(n):
                values[key] = n
    for key in ("prompt_tokens", "completion_tokens"):
        if key in values:
            TOKENS.labels(key).inc(values[key])
    if "total_tokens" in values:
        TOKENS.labels("total_tokens").inc(values["total_tokens"])
    if "cost_tokens" in values:
        COST.inc(values["cost_tokens"])
    USAGE.labels("cost" if "cost_tokens" in values else "tokens" if values else "missing").inc()
    return values


@contextmanager
def llm_call(step: str):
    if step not in ("answer", "router", "grade", "rewrite"):
        step = "other"
    started = perf_counter()
    call = {"usage": None}
    kind = None
    status = "error"
    try:
        yield call
        status = "ok"
    except Exception as exc:
        kind = getattr(exc, "kind", "internal")
        kind = kind if kind in ERROR_KINDS else "internal"
        LLM_ERRORS.labels(kind).inc()
        raise
    finally:
        elapsed = perf_counter() - started
        GENERATION.labels(step, status).observe(elapsed)
        usage = report_usage(call["usage"])
        if step == "answer" and status == "ok" and elapsed > 0 and "completion_tokens" in usage:
            OUTPUT_RATE.observe(usage["completion_tokens"] / elapsed)
        span(step, started, status, **usage, **({"error_type": kind} if kind else {}))

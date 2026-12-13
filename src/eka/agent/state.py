from typing import NotRequired, TypedDict

from eka.core.rag.retriever import RetrievedChunk


class AgentInput(TypedDict):
    tenant_id: str  # Supplied by the authenticated caller, never by the LLM.
    question: str
    query: NotRequired[str]


class AgentState(AgentInput):
    chunks: NotRequired[list[RetrievedChunk]]
    attempts: NotRequired[int]
    sufficient: NotRequired[bool]
    answer: NotRequired[str]
    timed_out: NotRequired[bool]

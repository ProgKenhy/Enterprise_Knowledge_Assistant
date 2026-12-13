from typing import NotRequired, TypedDict

from eka.core.rag.retriever import RetrievedChunk


class AgentInput(TypedDict):
    tenant_id: str  # Supplied by the authenticated caller, never by the LLM.
    user_id: NotRequired[str]
    question: str
    query: NotRequired[str]


class AgentState(AgentInput):
    action: NotRequired[str]
    chunks: NotRequired[list[RetrievedChunk]]
    attempts: NotRequired[int]
    sufficient: NotRequired[bool]
    answer: NotRequired[str]
    timed_out: NotRequired[bool]

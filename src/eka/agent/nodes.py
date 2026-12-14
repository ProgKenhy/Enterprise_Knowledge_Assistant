import json
import logging
import re
from uuid import UUID

from langgraph.runtime import Runtime

from eka import telemetry as tm
from eka.agent.state import AgentState
from eka.agent.tools import AgentTools, ToolContext
from eka.core.rag.generator import LLMProviderTimeoutError, grounded_input
from eka.core.rag.pipeline import RAGQueryPipeline
from eka.prompts import prompt

logger = logging.getLogger(__name__)

ROUTER = prompt("router")
DOC_ID = re.compile(r"\b[\da-f]{8}-(?:[\da-f]{4}-){3}[\da-f]{12}\b", re.I)

GRADE = prompt("grade")
REWRITE = prompt("rewrite")


def refuse(state: AgentState) -> dict:
    return {"answer": "В документах нет ответа"}


class RAGNodes:
    def __init__(self, pipeline: RAGQueryPipeline):
        self.pipeline = pipeline

    async def router(self, state: AgentState) -> dict:
        # Offline retrieval benchmarks have no authenticated document tools.
        if "user_id" not in state:
            return {"action": "search_kb"}
        try:
            raw = await self.pipeline.generator.complete(
                ROUTER, state["question"], json_mode=True, step="router"
            )
            decision = json.loads(raw)
        except json.JSONDecodeError:
            return {"action": "search_kb"}
        except (LLMProviderTimeoutError, TimeoutError):
            return {"action": "refuse", "timed_out": True}
        if isinstance(decision, dict) and decision.keys() == {"action"}:
            if decision["action"] in ("search_kb", "list_documents", "delete_document", "answer"):
                return {"action": decision["action"]}
        return {"action": "search_kb"}

    def answer(self, state: AgentState) -> dict:
        return {
            "answer": "Могу найти ответ в базе знаний, показать документы или запросить удаление."
        }

    async def list_documents(self, state: AgentState, runtime: Runtime[ToolContext]) -> dict:
        tools = AgentTools(state, self.pipeline, runtime.context)
        return {"answer": await tools.list_documents()}

    async def delete_document(self, state: AgentState, runtime: Runtime[ToolContext]) -> dict:
        ids = DOC_ID.findall(state["question"])
        if len(ids) != 1:
            return {"answer": "Укажите UUID одного документа для удаления."}
        tools = AgentTools(state, self.pipeline, runtime.context)
        pending = await tools.delete_document(UUID(ids[0]))
        return {"answer": f"{pending.message} документа {pending.doc_id} в течение 5 минут."}

    async def retrieve(self, state: AgentState) -> dict:
        query = state.get("query") or state["question"]
        chunks = await AgentTools(state, self.pipeline, None).search_kb(query)
        return {
            "query": query,
            "chunks": chunks,
            "attempts": state.get("attempts", 0),
        }

    async def grade(self, state: AgentState) -> dict:
        if not state["chunks"]:
            tm.VERDICTS.labels("empty").inc()
            return {"sufficient": False}
        context = self.pipeline.generator.format_context(state["chunks"])
        prompt = grounded_input(state["question"], context)
        try:
            raw = await self.pipeline.generator.complete(GRADE, prompt, json_mode=True)
            verdict = json.loads(raw)
        except json.JSONDecodeError:
            tm.VERDICTS.labels("invalid").inc()
            logger.warning("Agent grade returned invalid JSON")
            return {"sufficient": False}
        except (LLMProviderTimeoutError, TimeoutError):
            return {"sufficient": False, "timed_out": True}
        if (
            not isinstance(verdict, dict)
            or verdict.keys() != {"sufficient"}
            or not isinstance(verdict["sufficient"], bool)
        ):
            tm.VERDICTS.labels("invalid").inc()
            logger.warning("Agent grade returned an invalid verdict")
            return {"sufficient": False}
        tm.VERDICTS.labels("sufficient" if verdict["sufficient"] else "insufficient").inc()
        return {"sufficient": verdict["sufficient"]}

    async def rewrite(self, state: AgentState) -> dict:
        tm.REWRITES.inc()
        prompt = f"Вопрос: {state['question']}\nПоследний запрос: {state['query']}"
        try:
            query = await self.pipeline.generator.complete(REWRITE, prompt, step="rewrite")
        except (LLMProviderTimeoutError, TimeoutError):
            return {"timed_out": True}
        return {"query": query.strip(), "attempts": state["attempts"] + 1}

    async def generate(self, state: AgentState) -> dict:
        try:
            answer = await self.pipeline.generator.generate(state["question"], state["chunks"])
        except (LLMProviderTimeoutError, TimeoutError):
            return {"timed_out": True}
        return {"answer": answer}

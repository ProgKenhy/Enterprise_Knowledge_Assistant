import logging
from collections.abc import AsyncGenerator
from functools import cached_property
from typing import TYPE_CHECKING
from uuid import UUID

from eka.config import get_settings
from eka.core.rag.generator import OpenAIGenerator
from eka.core.rag.retriever import HybridRetriever, RetrievedChunk

if TYPE_CHECKING:
    from eka.agent.tools import ToolContext

logger = logging.getLogger(__name__)
settings = get_settings()


class RAGQueryPipeline:
    """
    Полный RAG-пайплайн: Retrieval → Generation.
    Используется в Chat API endpoints.
    """

    def __init__(self):
        self.retriever = HybridRetriever()
        self.generator = OpenAIGenerator()

    async def search(self, query: str, tenant_id: UUID) -> list[RetrievedChunk]:
        """Гибридный поиск. Возвращает топ чанков."""
        return await self.retriever.retrieve(query, tenant_id)

    @cached_property
    def agent_graph(self):
        from eka.agent import build_graph

        return build_graph(self)

    async def _run_agent(
        self, query: str, tenant_id: UUID, context: "ToolContext | None", *, stream: bool
    ):
        inputs = {"question": query, "tenant_id": str(tenant_id)}
        if context:
            if tenant_id != context.user.tenant_id:
                raise ValueError("Invalid tenant")
            inputs["user_id"] = str(context.user.id)
        return await self.agent_graph.ainvoke(
            inputs, context=context, interrupt_before=["generate"] if stream else None
        )

    async def chat(
        self,
        query: str,
        tenant_id: UUID,
        *,
        agent: bool = False,
        context: "ToolContext | None" = None,
    ) -> str:
        """Полный RAG: поиск → генерация ответа."""
        if agent:
            result = await self._run_agent(query, tenant_id, context, stream=False)
            return result["answer"]
        chunks = await self.search(query, tenant_id)
        logger.info("RAG retrieval returned %d chunks for tenant %s", len(chunks), tenant_id)
        return await self.generator.generate(query, chunks)

    async def chat_stream(
        self,
        query: str,
        tenant_id: UUID,
        *,
        agent: bool = False,
        context: "ToolContext | None" = None,
    ) -> AsyncGenerator[str, None]:
        """Потоковый RAG-ответ (для Server-Sent Events)."""
        if agent:
            # Stop before non-streaming generation so the provider is called only once.
            result = await self._run_agent(query, tenant_id, context, stream=True)
            if "answer" in result:
                yield result["answer"]
                return
            chunks = result["chunks"]
        else:
            chunks = await self.search(query, tenant_id)
        async for token in self.generator.generate_stream(query, chunks):
            yield token

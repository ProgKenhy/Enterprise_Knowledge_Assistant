from dataclasses import dataclass, field
from uuid import UUID

from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession

from eka.agent.state import AgentState
from eka.core.rag.pipeline import RAGQueryPipeline
from eka.db.models import User
from eka.repositories.document import get_documents
from eka.services.confirmation import PendingDelete, request_delete


@dataclass
class ToolContext:
    """Request-local dependencies and confirmation, excluded from graph state."""

    user: User
    db: AsyncSession
    redis: Redis
    pending: PendingDelete | None = field(default=None, init=False, repr=False)


class AgentTools:
    """Bind trusted state separately from the arguments available to the model."""

    def __init__(self, state: AgentState, pipeline: RAGQueryPipeline, context: ToolContext | None):
        self.pipeline = pipeline
        self.tenant = UUID(state["tenant_id"])
        self.context = context
        if context and (
            self.tenant != context.user.tenant_id or state.get("user_id") != str(context.user.id)
        ):
            raise ValueError("User context does not match the agent state")

    async def search_kb(self, query: str):
        return await self.pipeline.search(query, self.tenant)

    async def list_documents(self) -> str:
        if not self.context:
            raise ValueError("Authenticated user required")
        docs, total = await get_documents(self.tenant, self.context.db)
        lines = [f"Документов: {total}. Показано: {len(docs)}."]
        lines.extend(f"{' '.join(doc.title.split())} — {doc.id}" for doc in docs)
        return "\n".join(lines)

    async def delete_document(self, doc_id: UUID) -> PendingDelete:
        if not self.context:
            raise ValueError("Authenticated user required")
        pending = await request_delete(
            doc_id, self.context.user, self.context.db, self.context.redis
        )
        self.context.pending = pending
        return pending

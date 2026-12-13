from typing import Annotated

from fastapi import APIRouter, Depends
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession

from eka.agent.tools import ToolContext
from eka.api.v1.endpoints.chat import chat_response, stream_response
from eka.core.rag.pipeline import RAGQueryPipeline
from eka.db.models import User, UserRole
from eka.deps import (
    get_db_session,
    get_rag_pipeline,
    get_redis_client,
    get_user_by_token,
    require_role,
)
from eka.services.confirmation import Confirmation, confirm_delete

agent_router = APIRouter()


def get_tool_context(
    user: User = Depends(get_user_by_token),
    db: AsyncSession = Depends(get_db_session),
    redis: Redis = Depends(get_redis_client),
) -> ToolContext:
    return ToolContext(user, db, redis)


@agent_router.post("/chat")
async def agent_chat(
    query: str,
    context: ToolContext = Depends(get_tool_context),
    pipeline: RAGQueryPipeline = Depends(get_rag_pipeline),
):
    """Агент с инструментами, проверкой контекста и одним повторным поиском."""
    return await chat_response(query, context.user, pipeline, context)


@agent_router.post("/chat/stream")
async def agent_chat_stream(
    query: str,
    context: ToolContext = Depends(get_tool_context),
    pipeline: RAGQueryPipeline = Depends(get_rag_pipeline),
):
    """Потоковый ответ агента (SSE) с поддержкой события confirmation."""
    return stream_response(query, context.user, pipeline, context)


@agent_router.post("/confirm", status_code=204)
async def confirm(
    body: Confirmation,
    current_user: Annotated[User, Depends(require_role(UserRole.admin, UserRole.superadmin))],
    db: Annotated[AsyncSession, Depends(get_db_session)],
    redis: Annotated[Redis, Depends(get_redis_client)],
):
    """Подтвердить удаление одноразовым токеном в течение пяти минут."""
    await confirm_delete(body.token, current_user, db, redis)

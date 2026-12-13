import json
import logging

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse

from eka.core.rag.generator import LLMProviderError, LLMProviderTimeoutError
from eka.core.rag.pipeline import RAGQueryPipeline
from eka.db.models import User
from eka.deps import get_rag_pipeline, get_user_by_token

logger = logging.getLogger(__name__)

chat_router = APIRouter()


@chat_router.post("")
async def chat(
    query: str,
    agent: bool = True,
    current_user: User = Depends(get_user_by_token),
    pipeline: RAGQueryPipeline = Depends(get_rag_pipeline),
):
    """
    Агент проверяет контекст и при необходимости повторяет поиск до двух раз.
    agent=false включает однопроходный RAG.
    """
    logger.info(f"Chat request from user {current_user.id}, tenant {current_user.tenant_id}")

    try:
        answer = await pipeline.chat(query=query, tenant_id=current_user.tenant_id, agent=agent)
    except LLMProviderTimeoutError as exc:
        logger.warning("LLM provider timed out for user %s", current_user.id)
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="LLM provider timed out",
        ) from exc
    except LLMProviderError as exc:
        logger.error("LLM provider failed for user %s: %s", current_user.id, exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="LLM provider error",
        ) from exc

    return {"query": query, "answer": answer}


@chat_router.post("/stream")
async def chat_stream(
    query: str,
    agent: bool = True,
    current_user: User = Depends(get_user_by_token),
    pipeline: RAGQueryPipeline = Depends(get_rag_pipeline),
):
    """
    Потоковый ответ (SSE) после проверки контекста. agent=false отключает проверку.
    """

    async def event_generator():
        try:
            async for token in pipeline.chat_stream(
                query=query, tenant_id=current_user.tenant_id, agent=agent
            ):
                # Формат SSE: каждый кусок текста должен начинаться с "data: "
                yield f"data: {token}\n\n"

            # Сигнал окончания потока
            yield "data: [DONE]\n\n"
        except LLMProviderTimeoutError:
            logger.warning("LLM provider timed out during streaming for user %s", current_user.id)
            error = {"code": "llm_timeout", "message": "LLM provider timed out"}
            yield f"event: error\ndata: {json.dumps(error)}\n\n"
        except LLMProviderError as exc:
            logger.error("LLM provider stream failed for user %s: %s", current_user.id, exc)
            error = {"code": "llm_provider_error", "message": "LLM provider error"}
            yield f"event: error\ndata: {json.dumps(error)}\n\n"
        except Exception:
            logger.exception("Unexpected streaming error for user %s", current_user.id)
            error = {"code": "internal_error", "message": "Internal streaming error"}
            yield f"event: error\ndata: {json.dumps(error)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )

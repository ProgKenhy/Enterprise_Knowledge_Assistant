import json

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse, StreamingResponse

from eka import telemetry as tm
from eka.agent.tools import ToolContext
from eka.core.rag.generator import LLMProviderError, LLMProviderTimeoutError
from eka.core.rag.pipeline import RAGQueryPipeline
from eka.db.models import User
from eka.deps import get_rag_pipeline, get_user_by_token

chat_router = APIRouter()


@chat_router.post("")
async def chat(
    query: str,
    current_user: User = Depends(get_user_by_token),
    pipeline: RAGQueryPipeline = Depends(get_rag_pipeline),
):
    """Ответ по документам за один проход поиска."""
    return await chat_response(query, current_user, pipeline)


async def chat_response(
    query: str, current_user: User, pipeline: RAGQueryPipeline, context: ToolContext | None = None
):
    trace = tm.Trace("agent" if context else "rag")
    headers = {"X-Trace-ID": trace.id}
    try:
        with tm.chat_trace(trace):
            answer = await pipeline.chat(
                query=query,
                tenant_id=current_user.tenant_id,
                agent=context is not None,
                context=context,
            )
            trace.text(answer)
    except LLMProviderTimeoutError:
        raise HTTPException(
            headers=headers,
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="LLM provider timed out",
        ) from None
    except LLMProviderError:
        raise HTTPException(
            headers=headers,
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="LLM provider error",
        ) from None
    except HTTPException as exc:
        exc.headers = {**(exc.headers or {}), **headers}
        raise
    except Exception:
        raise HTTPException(500, "Chat failed", headers=headers) from None

    body = {"query": query, "answer": answer}
    if context and context.pending:
        body["confirmation"] = context.pending
    return JSONResponse(jsonable_encoder(body), headers=headers)


@chat_router.post("/stream")
async def chat_stream(
    query: str,
    current_user: User = Depends(get_user_by_token),
    pipeline: RAGQueryPipeline = Depends(get_rag_pipeline),
):
    """Потоковый ответ (SSE) за один проход поиска."""
    return stream_response(query, current_user, pipeline)


def stream_response(
    query: str, current_user: User, pipeline: RAGQueryPipeline, context: ToolContext | None = None
) -> StreamingResponse:
    trace = tm.Trace("agent" if context else "rag")

    async def event_generator():
        try:
            with tm.chat_trace(trace):
                async for token in pipeline.chat_stream(
                    query=query,
                    tenant_id=current_user.tenant_id,
                    agent=context is not None,
                    context=context,
                ):
                    # Формат SSE: каждый кусок текста должен начинаться с "data: "
                    trace.text(token)
                    data = token.replace("\r\n", "\n").replace("\r", "\n").replace("\n", "\ndata: ")
                    yield f"data: {data}\n\n"

                if context and context.pending:
                    yield f"event: confirmation\ndata: {context.pending.model_dump_json()}\n\n"
                # Сигнал окончания потока
                yield "data: [DONE]\n\n"
        except LLMProviderTimeoutError:
            error = {"code": "llm_timeout", "message": "LLM provider timed out"}
            yield f"event: error\ndata: {json.dumps(error)}\n\n"
        except LLMProviderError:
            error = {"code": "llm_provider_error", "message": "LLM provider error"}
            yield f"event: error\ndata: {json.dumps(error)}\n\n"
        except HTTPException as exc:
            error = {"code": exc.status_code, "message": exc.detail}
            yield f"event: error\ndata: {json.dumps(error)}\n\n"
        except Exception:
            error = {"code": "internal_error", "message": "Internal streaming error"}
            yield f"event: error\ndata: {json.dumps(error)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "X-Trace-ID": trace.id,
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )

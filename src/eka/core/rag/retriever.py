import asyncio
import logging
from dataclasses import dataclass, field
from uuid import UUID

from fastembed import SparseTextEmbedding, TextEmbedding
from prometheus_client import Counter
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Condition,
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
    ScoredPoint,
    SearchParams,
    SparseVector,
)

from eka.config import get_settings
from eka.core.indexing.vector_store import get_qdrant

logger = logging.getLogger(__name__)
settings = get_settings()
RAG_SEARCH_BRANCH_FAILURES = Counter(
    "rag_search_branch_failures_total",
    "Number of failed dense or sparse search branches",
    ["branch"],
)


@dataclass
class RetrievedChunk:
    """Результат поиска с метаданными."""

    chunk_id: str
    document_id: UUID
    tenant_id: UUID
    text: str
    score: float
    metadata: dict = field(default_factory=dict)
    parent_text: str | None = None


class HybridRetriever:
    """
    Гибридный retriever с RRF (Reciprocal Rank Fusion).
    Комбинирует семантический (dense) и ключевой (sparse/BM25) поиск.
    """

    def __init__(
        self,
        dense_model_name: str | None = None,
        sparse_model_name: str = "Qdrant/bm25",
        top_k: int | None = None,
    ):
        self.dense_model_name = dense_model_name or settings.EMBEDDING_DENSE_MODEL
        self.sparse_model_name = sparse_model_name or settings.EMBEDDING_SPARSE_MODEL
        self.top_k = top_k or settings.RETRIEVAL_TOP_K

        self._dense_model: TextEmbedding | None = None
        self._sparse_model: SparseTextEmbedding | None = None

    @property
    def dense_model(self) -> TextEmbedding:
        if self._dense_model is None:
            logger.info(f"Loading dense model: {self.dense_model_name}")
            self._dense_model = TextEmbedding(model_name=self.dense_model_name)
        return self._dense_model

    @property
    def sparse_model(self) -> SparseTextEmbedding:
        if self._sparse_model is None:
            logger.info(f"Loading sparse model: {self.sparse_model_name}")
            self._sparse_model = SparseTextEmbedding(model_name=self.sparse_model_name)
        return self._sparse_model

    async def retrieve(
        self,
        query: str,
        tenant_id: UUID,
        document_ids: list[UUID] | None = None,
    ) -> list[RetrievedChunk]:
        qdrant = get_qdrant()

        # 1. Создаем эмбеддинги запроса
        dense_embedding_task = asyncio.to_thread(
            lambda: list(self.dense_model.query_embed(query))[0].tolist()
        )
        sparse_embedding_task = asyncio.to_thread(
            lambda: list(self.sparse_model.query_embed(query))[0]
        )

        # Выполняем оба эмбеддинга параллельно
        dense_query_vector, sparse_raw = await asyncio.gather(
            dense_embedding_task, sparse_embedding_task
        )

        sparse_query_vector = SparseVector(
            indices=sparse_raw.indices.tolist(),
            values=sparse_raw.values.tolist(),
        )

        # 2. Формируем фильтр (ОБЯЗАТЕЛЬНО tenant_id для безопасности)
        must_conditions: list[Condition] = [
            FieldCondition(key="tenant_id", match=MatchValue(value=str(tenant_id)))
        ]
        if document_ids:
            must_conditions.append(
                FieldCondition(
                    key="document_id",
                    match=MatchAny(any=[str(d) for d in document_ids]),
                )
            )
        search_filter = Filter(must=must_conditions)

        # 3. Параллельный поиск
        dense_results, sparse_results = await self._parallel_search(
            qdrant, dense_query_vector, sparse_query_vector, search_filter
        )

        # 4. RRF Fusion
        fused_results = self._rrf_fusion(dense_results, sparse_results)

        # 5. Конвертация в формат приложения
        chunks = []
        for point in fused_results[: self.top_k]:
            payload = point.payload or {}
            chunks.append(
                RetrievedChunk(
                    chunk_id=str(point.id),
                    document_id=UUID(payload["document_id"]),
                    tenant_id=UUID(payload["tenant_id"]),
                    text=payload.get("text", ""),
                    score=point.score,
                    metadata=payload,
                    parent_text=payload.get("parent_text"),
                )
            )
        return chunks

    async def _parallel_search(
        self,
        qdrant: AsyncQdrantClient,
        dense_vector: list[float],
        sparse_vector: SparseVector,
        search_filter: Filter,
    ) -> tuple[list[ScoredPoint], list[ScoredPoint]]:
        async def run_dense() -> list[ScoredPoint] | Exception:
            try:
                r = await qdrant.query_points(
                    collection_name=settings.QDRANT_COLLECTION,
                    query=dense_vector,
                    using="dense",
                    query_filter=search_filter,
                    limit=self.top_k * 2,
                    search_params=SearchParams(hnsw_ef=128, exact=False),
                    with_payload=True,
                )
                return r.points
            except Exception as e:
                logger.exception("Dense search failed")
                RAG_SEARCH_BRANCH_FAILURES.labels("dense").inc()
                return e

        async def run_sparse() -> list[ScoredPoint] | Exception:
            try:
                r = await qdrant.query_points(
                    collection_name=settings.QDRANT_COLLECTION,
                    query=sparse_vector,
                    using="sparse",
                    query_filter=search_filter,
                    limit=self.top_k * 2,
                    with_payload=True,
                )
                return r.points
            except Exception as e:
                logger.exception("Sparse search failed")
                RAG_SEARCH_BRANCH_FAILURES.labels("sparse").inc()
                return e

        dense_result, sparse_result = await asyncio.gather(run_dense(), run_sparse())

        if isinstance(dense_result, Exception) and isinstance(sparse_result, Exception):
            raise RuntimeError("Both dense and sparse searches failed") from dense_result

        dense_points = [] if isinstance(dense_result, Exception) else dense_result
        sparse_points = [] if isinstance(sparse_result, Exception) else sparse_result
        return dense_points, sparse_points

    def _rrf_fusion(
        self,
        dense_results: list[ScoredPoint],
        sparse_results: list[ScoredPoint],
        k: int = 60,  # Стандартная константа для RRF
    ) -> list[ScoredPoint]:
        scores: dict = {}

        for rank, point in enumerate(dense_results):
            chunk_id = str(point.id)
            if chunk_id not in scores:
                scores[chunk_id] = {"point": point, "score": 0.0}
            scores[chunk_id]["score"] += 1.0 / (k + rank + 1)

        for rank, point in enumerate(sparse_results):
            chunk_id = str(point.id)
            if chunk_id not in scores:
                scores[chunk_id] = {"point": point, "score": 0.0}
            scores[chunk_id]["score"] += 1.0 / (k + rank + 1)

        sorted_items = sorted(scores.values(), key=lambda x: x["score"], reverse=True)

        result = []
        for item in sorted_items:
            point = item["point"]
            point.score = item["score"]
            result.append(point)

        return result


def prepare_generation_context(
    chunks: list[RetrievedChunk],
    max_context_length: int = 4000,
) -> tuple[str, list[RetrievedChunk]]:
    """
    Подготавливает контекст для LLM:
    1. Дедуплицирует чанки по parent_id (из metadata).
    2. Использует parent_text для контекста, если он есть, иначе text.
    3. Ограничивает итоговый размер сформированного контекста по символам.

    Возвращает:
    - context_str: строка контекста для LLM
    - unique_chunks: список уникальных чанков для отображения источников
    """
    seen_parents: set[str] = set()
    unique_chunks: list[RetrievedChunk] = []
    context_parts: list[str] = []
    current_length = 0

    for chunk in chunks:
        parent_id = chunk.metadata.get("parent_id")

        # 1. Дедупликация по parent_id
        if parent_id:
            if parent_id in seen_parents:
                # Если родитель уже был, просто добавляем чанк в источники (если его там нет)
                if chunk not in unique_chunks:
                    unique_chunks.append(chunk)
                continue
            seen_parents.add(parent_id)

        # 2. Выбор текста для контекста
        context_text = chunk.parent_text if chunk.parent_text else chunk.text

        # 3. Проверка лимита по длине уже отформатированной строки
        formatted_part = f"[Фрагмент {len(context_parts) + 1}]\n{context_text}"
        separator = "\n\n" if context_parts else ""
        addition_length = len(separator) + len(formatted_part)
        if current_length + addition_length > max_context_length:
            break

        # 4. Добавляем в контекст и источники
        context_parts.append(formatted_part)
        current_length += addition_length
        unique_chunks.append(chunk)

    if not context_parts:
        return "", unique_chunks

    context_str = "\n\n".join(context_parts)
    return context_str, unique_chunks

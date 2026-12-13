import asyncio
import logging
import re
from dataclasses import dataclass, field
from math import log
from typing import Literal
from uuid import UUID

from fastembed import SparseTextEmbedding, TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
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
_reranker: TextCrossEncoder | None = None
_reranker_model_name: str | None = None
_WORD_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)
RAG_SEARCH_BRANCH_FAILURES = Counter(
    "rag_search_branch_failures_total",
    "Number of failed dense or sparse search branches",
    ["branch"],
)


def _get_reranker(name: str) -> TextCrossEncoder:
    """Load one cross-encoder lazily and reuse it across requests."""
    global _reranker, _reranker_model_name
    if _reranker is None or _reranker_model_name != name:
        logger.info("Loading reranker model: %s", name)
        _reranker = TextCrossEncoder(model_name=name)
        _reranker_model_name = name
    return _reranker


async def rerank(
    query: str,
    chunks: list["RetrievedChunk"],
    model: str,
    top_n: int,
) -> list["RetrievedChunk"]:
    """Score candidate chunks off the event loop and return the best ones."""
    if not chunks or top_n <= 0:
        return []

    def _score() -> list[float]:
        return list(_get_reranker(model).rerank(query, [chunk.text for chunk in chunks]))

    scores = await asyncio.to_thread(_score)
    if len(scores) != len(chunks):
        raise RuntimeError(
            f"Reranker returned {len(scores)} scores for {len(chunks)} candidate chunks"
        )
    order = sorted(range(len(chunks)), key=lambda index: scores[index], reverse=True)
    return [chunks[index] for index in order[:top_n]]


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
        mode: Literal["hybrid", "dense", "sparse"] = "hybrid",
    ) -> list[RetrievedChunk]:
        if tenant_id is None:
            raise ValueError("tenant_id is required")
        if mode not in {"hybrid", "dense", "sparse"}:
            raise ValueError(f"Unsupported retrieval mode: {mode}")

        qdrant = get_qdrant()

        dense_query_vector: list[float] | None = None
        sparse_query_vector: SparseVector | None = None
        if mode == "hybrid":
            dense_task = asyncio.to_thread(
                lambda: list(self.dense_model.query_embed(query))[0].tolist()
            )
            sparse_task = asyncio.to_thread(lambda: list(self.sparse_model.query_embed(query))[0])
            dense_query_vector, sparse_raw = await asyncio.gather(dense_task, sparse_task)
            sparse_query_vector = SparseVector(
                indices=sparse_raw.indices.tolist(),
                values=sparse_raw.values.tolist(),
            )
        elif mode == "dense":
            dense_query_vector = await asyncio.to_thread(
                lambda: list(self.dense_model.query_embed(query))[0].tolist()
            )
        else:
            sparse_raw = await asyncio.to_thread(
                lambda: list(self.sparse_model.query_embed(query))[0]
            )
            sparse_query_vector = SparseVector(
                indices=sparse_raw.indices.tolist(),
                values=sparse_raw.values.tolist(),
            )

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

        if mode == "hybrid":
            assert dense_query_vector is not None
            assert sparse_query_vector is not None
            dense_results, sparse_results = await self._parallel_search(
                qdrant, dense_query_vector, sparse_query_vector, search_filter
            )
            results = self._rrf_fusion(dense_results, sparse_results)
            results = self._rerank_lexical_matches(query, results)
        elif mode == "dense":
            assert dense_query_vector is not None
            results = await self._single_search(qdrant, dense_query_vector, "dense", search_filter)
        else:
            assert sparse_query_vector is not None
            results = await self._single_search(
                qdrant, sparse_query_vector, "sparse", search_filter
            )

        chunks = []
        for point in results[: self.top_k]:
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

        if settings.RERANKER_ENABLED:
            chunks = await rerank(
                query,
                chunks,
                settings.RERANKER_MODEL,
                settings.RERANK_TOP_K,
            )
        return chunks

    async def _single_search(
        self,
        qdrant: AsyncQdrantClient,
        query_vector: list[float] | SparseVector,
        using: Literal["dense", "sparse"],
        search_filter: Filter,
    ) -> list[ScoredPoint]:
        try:
            response = await qdrant.query_points(
                collection_name=settings.QDRANT_COLLECTION,
                query=query_vector,
                using=using,
                query_filter=search_filter,
                limit=self.top_k * 2,
                search_params=SearchParams(hnsw_ef=128, exact=False) if using == "dense" else None,
                with_payload=True,
            )
            return response.points
        except Exception:
            logger.exception("%s search failed", using.capitalize())
            RAG_SEARCH_BRANCH_FAILURES.labels(using).inc()
            raise

    def _rerank_lexical_matches(
        self,
        query: str,
        points: list[ScoredPoint],
    ) -> list[ScoredPoint]:
        query_terms = _normalized_terms(query)
        if not query_terms or not points:
            return points

        point_terms = [
            _normalized_terms(str((point.payload or {}).get("text", ""))) for point in points
        ]
        document_frequency = {
            term: sum(term in terms for terms in point_terms) for term in query_terms
        }
        term_weights = {
            term: log((len(points) + 1) / (frequency + 1)) + 1
            for term, frequency in document_frequency.items()
        }

        ranked_points = list(zip(points, point_terms, strict=True))
        ranked_points.sort(
            key=lambda item: (
                sum(term_weights[term] for term in query_terms if term in item[1]),
                item[0].score or 0.0,
            ),
            reverse=True,
        )
        return [point for point, _ in ranked_points]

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


def _normalized_terms(text: str) -> set[str]:
    return {
        token[:6] if len(token) > 6 else token
        for token in _WORD_PATTERN.findall(text.lower())
        if len(token) >= 4
    }


def prepare_generation_context(
    chunks: list[RetrievedChunk],
    max_context_length: int = 4000,
    include_parent_context: bool = False,
) -> tuple[str, list[RetrievedChunk]]:
    """
    Подготавливает контекст для LLM:
    1. Использует найденный child-чанк, а не весь родительский текст.
    2. Ограничивает итоговый размер сформированного контекста по символам.

    Возвращает:
    - context_str: строка контекста для LLM
    - included_chunks: чанки, текст которых попал в контекст
    """
    included_chunks: list[RetrievedChunk] = []
    context_parts: list[str] = []
    current_length = 0
    included_parent_ids: set[str] = set()

    for chunk in chunks:
        parent_id = str(chunk.metadata.get("parent_id", ""))
        if include_parent_context and parent_id and parent_id in included_parent_ids:
            continue
        context_text = chunk.parent_text or chunk.text if include_parent_context else chunk.text
        if not context_text.strip():
            continue

        separator = "\n\n" if context_parts else ""
        header = f"[Фрагмент {len(context_parts) + 1}]\n"
        available_length = max_context_length - current_length - len(separator) - len(header)
        if available_length <= 0:
            break

        if len(context_text) > available_length:
            context_text = context_text[:available_length].rstrip()
        if not context_text:
            break

        formatted_part = f"{header}{context_text}"
        addition_length = len(separator) + len(formatted_part)

        # 4. Добавляем в контекст и источники
        context_parts.append(formatted_part)
        current_length += addition_length
        included_chunks.append(chunk)
        if include_parent_context and parent_id:
            included_parent_ids.add(parent_id)

    if not context_parts:
        return "", included_chunks

    context_str = "\n\n".join(context_parts)
    return context_str, included_chunks

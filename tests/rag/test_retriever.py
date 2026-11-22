import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from qdrant_client.models import FieldCondition, Filter, MatchValue, ScoredPoint

from eka.core.rag.generator import OpenAIGenerator
from eka.core.rag.retriever import HybridRetriever, RetrievedChunk, prepare_generation_context


@pytest.fixture
def mock_qdrant():
    qdrant = AsyncMock()
    qdrant.query_points.return_value = MagicMock(points=[])
    return qdrant


@pytest.fixture
def retriever():
    # Мокируем тяжелые ML-модели, чтобы тесты летали
    with (
        patch("eka.core.rag.retriever.TextEmbedding") as mock_dense,
        patch("eka.core.rag.retriever.SparseTextEmbedding") as mock_sparse,
    ):
        mock_dense = MagicMock()
        mock_dense.query_embed.return_value = [MagicMock(tolist=lambda: [0.1, 0.2])]

        mock_sparse = MagicMock()
        sparse_vec = MagicMock()
        sparse_vec.indices.tolist.return_value = [1]
        sparse_vec.values.tolist.return_value = [0.5]
        mock_sparse.query_embed.return_value = [sparse_vec]

        mock_dense.return_value = mock_dense
        mock_sparse.return_value = mock_sparse

        r = HybridRetriever()
        r._dense_model = mock_dense
        r._sparse_model = mock_sparse
        return r


@pytest.mark.asyncio
async def test_retriever_strict_tenant_filter_in_db(retriever, mock_qdrant):
    """
    Проверяем, что Retriever формирует жесткий Must-фильтр
    по tenant_id при обращении к Qdrant.
    """
    tenant_id = uuid.uuid4()

    with patch("eka.core.rag.retriever.get_qdrant", return_value=mock_qdrant):
        await retriever.retrieve("test query", tenant_id)

    # Qdrant вызывается дважды (dense и sparse)
    assert mock_qdrant.query_points.call_count == 2

    for call in mock_qdrant.query_points.call_args_list:
        query_filter = call.kwargs.get("query_filter")
        assert isinstance(query_filter, Filter), "Фильтр обязан быть передан в Qdrant!"

        must_conditions = query_filter.must or []

        # Ищем условие tenant_id в секции must (обязательные условия)
        tenant_conditions = [
            cond
            for cond in must_conditions
            if isinstance(cond, FieldCondition) and cond.key == "tenant_id"
        ]

        assert len(tenant_conditions) == 1, "Должно быть ровно одно жесткое условие по tenant_id"
        match_obj = tenant_conditions[0].match

        assert isinstance(match_obj, MatchValue), (
            "Для tenant_id должен использоваться точный матч (MatchValue), "
            "а не поиск по тексту (MatchText) или списку (MatchAny)."
        )
        assert match_obj.value == str(tenant_id), (
            "Обнаружена уязвимость: в фильтр ушел чужой tenant_id!"
        )


def test_rrf_fusion_math(retriever):
    """Проверяем, что RRF (Reciprocal Rank Fusion) повышает документы,
    найденные и в dense, и в sparse индексах."""
    p1 = ScoredPoint(id="1", version=1, score=0.9, payload={"text": "a"})
    p2 = ScoredPoint(id="2", version=1, score=0.8, payload={"text": "b"})

    dense_res = [p1, p2]
    sparse_res = [p2]  # p2 есть в обоих

    fused = retriever._rrf_fusion(dense_res, sparse_res, k=60)

    assert str(fused[0].id) == "2", "Элемент из обоих индексов должен быть первым"


@pytest.mark.asyncio
async def test_retriever_passes_parent_text_to_generator_context(retriever, mock_qdrant):
    tenant_id = uuid.uuid4()
    document_id = uuid.uuid4()
    point = ScoredPoint(
        id="child_1",
        version=1,
        score=0.95,
        payload={
            "document_id": str(document_id),
            "tenant_id": str(tenant_id),
            "parent_id": "parent_123",
            "text": "Краткий child-чанк для поиска",
            "parent_text": "Полный родительский контекст",
        },
    )
    mock_qdrant.query_points.return_value = MagicMock(points=[point])

    with patch("eka.core.rag.retriever.get_qdrant", return_value=mock_qdrant):
        chunks = await retriever.retrieve("test query", tenant_id)

    with patch("eka.core.rag.generator.settings") as mock_settings:
        mock_settings.LLM_PROVIDER = "openrouter"
        mock_settings.LLM_MODEL = "test-model"
        mock_settings.OPENAI_API_KEY = "test-key"
        mock_settings.OPENAI_BASE_URL = "https://test.api/v1"
        generator = OpenAIGenerator()

    context = generator._format_context(chunks)

    assert "Полный родительский контекст" in context
    assert "Краткий child-чанк для поиска" not in context


def test_prepare_generation_context_uses_parent_text(retriever):
    """
    Если оба текста заданы, контекст должен содержать parent_text, а не text.
    """
    tenant_id = uuid.uuid4()
    chunks = [
        RetrievedChunk(
            chunk_id="child_1",
            document_id=uuid.uuid4(),
            tenant_id=tenant_id,
            text="Краткий child-чанк для поиска",  # НЕ должен попасть в контекст
            score=0.95,
            metadata={"parent_id": "parent_123"},
            parent_text="Полный родительский контекст с подробным описанием.",  # ДОЛЖЕН попасть
        )
    ]

    context_str, unique_chunks = prepare_generation_context(chunks, max_context_length=4000)

    assert "Полный родительский контекст" in context_str
    assert "Краткий child-чанк для поиска" not in context_str
    assert len(unique_chunks) == 1


def test_prepare_generation_context_deduplicates_by_parent(retriever):
    """
    ТРЕБОВАНИЕ: Если несколько child-чанков одного parent попали в выдачу,
    parent в контекст должен войти один раз, иначе контекст раздувается.
    """
    tenant_id = uuid.uuid4()
    doc_id = uuid.uuid4()
    chunks = [
        RetrievedChunk(
            chunk_id="child_1",
            document_id=doc_id,
            tenant_id=tenant_id,
            text="Child 1",
            score=0.9,
            metadata={"parent_id": "parent_123"},
            parent_text="Общий родительский текст",
        ),
        RetrievedChunk(
            chunk_id="child_2",
            document_id=doc_id,
            tenant_id=tenant_id,
            text="Child 2",
            score=0.85,
            metadata={"parent_id": "parent_123"},  # Тот же parent
            parent_text="Общий родительский текст",
        ),
    ]

    context_str, unique_chunks = prepare_generation_context(chunks, max_context_length=4000)

    # Родительский текст встречается в контексте строго 1 раз
    assert context_str.count("Общий родительский текст") == 1
    # Но оба чанка остаются в списке источников для отображения пользователю
    assert len(unique_chunks) == 2


def test_prepare_generation_context_limits_size(retriever):
    """
    ТРЕБОВАНИЕ: Ограничить итоговый размер контекста.
    """
    tenant_id = uuid.uuid4()
    doc_id = uuid.uuid4()

    large_text = "A" * 3000

    chunks = [
        RetrievedChunk(
            chunk_id="1",
            document_id=doc_id,
            tenant_id=tenant_id,
            text="Child 1",
            score=0.9,
            metadata={"parent_id": "p1"},
            parent_text=large_text,
        ),
        RetrievedChunk(
            chunk_id="2",
            document_id=doc_id,
            tenant_id=tenant_id,
            text="Child 2",
            score=0.8,
            metadata={"parent_id": "p2"},
            parent_text="B" * 3000,
        ),
    ]

    # Лимит 3500 символов должен пропустить только первый чанк
    context_str, unique_chunks = prepare_generation_context(chunks, max_context_length=3500)

    assert "A" * 3000 in context_str
    assert "B" * 3000 not in context_str
    assert len(context_str) <= 3500
    assert len(unique_chunks) == 1  # Второй чанк отсечён из-за лимита


def test_prepare_generation_context_rejects_oversized_first_chunk(retriever):
    chunk = RetrievedChunk(
        chunk_id="1",
        document_id=uuid.uuid4(),
        tenant_id=uuid.uuid4(),
        text="Короткий child",
        score=0.9,
        metadata={"parent_id": "p1"},
        parent_text="A" * 5000,
    )

    context_str, unique_chunks = prepare_generation_context([chunk], max_context_length=1000)

    assert context_str == ""
    assert len(context_str) <= 1000
    assert unique_chunks == []


def test_prepare_generation_context_fallback_to_text(retriever):
    """
    Если parent_text отсутствует (например, старый документ),
    используется обычный text чанка.
    """
    tenant_id = uuid.uuid4()
    chunks = [
        RetrievedChunk(
            chunk_id="1",
            document_id=uuid.uuid4(),
            tenant_id=tenant_id,
            text="Текст чанка без родителя",
            score=0.9,
            metadata={},
            parent_text=None,
        )
    ]

    context_str, unique_chunks = prepare_generation_context(chunks, max_context_length=4000)

    assert "Текст чанка без родителя" in context_str

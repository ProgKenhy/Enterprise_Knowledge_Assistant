import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from qdrant_client.models import (
    FieldCondition,
    Filter,
    MatchValue,
    ScoredPoint,
    SparseVector,
)

from eka.core.rag import retriever as retriever_module
from eka.core.rag.generator import OpenAIGenerator
from eka.core.rag.retriever import (
    HybridRetriever,
    RetrievedChunk,
    prepare_generation_context,
)


@pytest.mark.asyncio
async def test_cross_encoder_rerank_uses_fake_scores_and_preserves_chunk_objects():
    chunks = [
        RetrievedChunk("first", uuid.uuid4(), uuid.uuid4(), "первый", 0.9),
        RetrievedChunk("second", uuid.uuid4(), uuid.uuid4(), "второй", 0.8),
        RetrievedChunk("third", uuid.uuid4(), uuid.uuid4(), "третий", 0.7),
    ]

    class FakeReranker:
        def rerank(self, query, documents):
            assert query == "запрос"
            assert documents == ["первый", "второй", "третий"]
            return [0.1, 0.9, 0.2]

    with patch.object(retriever_module, "_get_reranker", return_value=FakeReranker()):
        ranked = await retriever_module.rerank("запрос", chunks, "fake", top_n=2)

    assert [chunk.chunk_id for chunk in ranked] == ["second", "third"]
    assert ranked[0] is chunks[1]


@pytest.mark.asyncio
async def test_cross_encoder_disabled_keeps_previous_result_count_and_order(retriever, mock_qdrant):
    tenant_id = uuid.uuid4()
    points = [
        ScoredPoint(
            id="first",
            version=1,
            score=0.9,
            payload={
                "document_id": str(uuid.uuid4()),
                "tenant_id": str(tenant_id),
                "text": "первый",
            },
        ),
        ScoredPoint(
            id="second",
            version=1,
            score=0.8,
            payload={
                "document_id": str(uuid.uuid4()),
                "tenant_id": str(tenant_id),
                "text": "второй",
            },
        ),
    ]
    mock_qdrant.query_points.return_value = MagicMock(points=points)

    with (
        patch.object(retriever_module.settings, "RERANKER_ENABLED", False),
        patch.object(retriever_module, "rerank", new=AsyncMock()) as rerank_mock,
        patch("eka.core.rag.retriever.get_qdrant", return_value=mock_qdrant),
    ):
        result = await retriever.retrieve("query", tenant_id, mode="dense")

    assert [chunk.chunk_id for chunk in result] == ["first", "second"]
    rerank_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_cross_encoder_does_not_change_tenant_filter(retriever, mock_qdrant):
    tenant_id = uuid.uuid4()
    point = ScoredPoint(
        id="chunk",
        version=1,
        score=0.5,
        payload={
            "document_id": str(uuid.uuid4()),
            "tenant_id": str(tenant_id),
            "text": "текст",
        },
    )
    mock_qdrant.query_points.return_value = MagicMock(points=[point])

    with (
        patch.object(retriever_module.settings, "RERANKER_ENABLED", True),
        patch.object(retriever_module.settings, "RERANK_TOP_K", 1),
        patch.object(retriever_module, "rerank", new=AsyncMock(side_effect=lambda *args: args[1])),
        patch("eka.core.rag.retriever.get_qdrant", return_value=mock_qdrant),
    ):
        await retriever.retrieve("query", tenant_id, mode="dense")

    query_filter = mock_qdrant.query_points.call_args.kwargs["query_filter"]
    tenant_conditions = [
        condition
        for condition in query_filter.must
        if isinstance(condition, FieldCondition) and condition.key == "tenant_id"
    ]
    assert len(tenant_conditions) == 1
    assert isinstance(tenant_conditions[0].match, MatchValue)
    assert tenant_conditions[0].match.value == str(tenant_id)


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
@pytest.mark.parametrize(
    ("mode", "expected_branches"),
    [
        ("hybrid", {"dense", "sparse"}),
        ("dense", {"dense"}),
        ("sparse", {"sparse"}),
    ],
)
async def test_retriever_strict_tenant_filter_in_db(
    retriever, mock_qdrant, mode, expected_branches
):
    """
    Проверяем, что Retriever формирует жесткий Must-фильтр
    по tenant_id при обращении к Qdrant.
    """
    tenant_id = uuid.uuid4()

    with patch("eka.core.rag.retriever.get_qdrant", return_value=mock_qdrant):
        await retriever.retrieve("test query", tenant_id, mode=mode)

    assert mock_qdrant.query_points.call_count == len(expected_branches)
    assert {call.kwargs["using"] for call in mock_qdrant.query_points.call_args_list} == (
        expected_branches
    )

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


@pytest.mark.asyncio
async def test_retriever_rejects_missing_tenant_id(retriever):
    with pytest.raises(ValueError, match="tenant_id is required"):
        await retriever.retrieve("test query", None)
    with pytest.raises(TypeError):
        retriever.retrieve("test query")


@pytest.mark.asyncio
async def test_retriever_rejects_unknown_mode(retriever):
    with pytest.raises(ValueError, match="Unsupported retrieval mode"):
        await retriever.retrieve("test query", uuid.uuid4(), mode="unknown")


def test_rrf_fusion_math(retriever):
    """Проверяем, что RRF (Reciprocal Rank Fusion) повышает документы,
    найденные и в dense, и в sparse индексах."""
    p1 = ScoredPoint(id="1", version=1, score=0.9, payload={"text": "a"})
    p2 = ScoredPoint(id="2", version=1, score=0.8, payload={"text": "b"})

    dense_res = [p1, p2]
    sparse_res = [p2]  # p2 есть в обоих

    fused = retriever._rrf_fusion(dense_res, sparse_res, k=60)

    assert str(fused[0].id) == "2", "Элемент из обоих индексов должен быть первым"
    assert [str(point.id) for point in fused] == ["2", "1"]
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert fused[1].score == pytest.approx(1 / 61)


@pytest.mark.asyncio
async def test_parallel_search_returns_empty_results_when_both_branches_are_empty(
    retriever, mock_qdrant
):
    results = await retriever._parallel_search(
        mock_qdrant, [0.1, 0.2], SparseVector(indices=[1], values=[0.5]), uuid.uuid4()
    )

    assert results == ([], [])


@pytest.mark.asyncio
@pytest.mark.parametrize("failed_branch", ["dense", "sparse"])
async def test_parallel_search_uses_successful_branch_when_other_fails(
    retriever, mock_qdrant, failed_branch, caplog
):
    tenant = uuid.uuid4()
    point = ScoredPoint(id="chunk", version=1, score=0.5, payload={"tenant_id": str(tenant)})

    async def query_points(**kwargs):
        if kwargs["using"] == failed_branch:
            raise RuntimeError(f"{failed_branch} unavailable")
        return MagicMock(points=[point])

    mock_qdrant.query_points.side_effect = query_points

    with patch("eka.core.rag.retriever.RAG_SEARCH_BRANCH_FAILURES") as failures:
        results = await retriever._parallel_search(
            mock_qdrant, [0.1, 0.2], SparseVector(indices=[1], values=[0.5]), tenant
        )

    assert results[0 if failed_branch == "sparse" else 1] == [point]
    assert results[1 if failed_branch == "sparse" else 0] == []
    failures.labels.assert_called_once_with(failed_branch)
    failures.labels.return_value.inc.assert_called_once_with()
    assert f"{failed_branch.capitalize()} search failed" in caplog.text


@pytest.mark.asyncio
async def test_parallel_search_raises_when_both_branches_fail(retriever, mock_qdrant, caplog):
    async def query_points(**kwargs):
        raise RuntimeError(f"{kwargs['using']} unavailable")

    mock_qdrant.query_points.side_effect = query_points

    with (
        patch("eka.core.rag.retriever.RAG_SEARCH_BRANCH_FAILURES") as failures,
        pytest.raises(RuntimeError, match="Both dense and sparse searches failed"),
    ):
        await retriever._parallel_search(
            mock_qdrant, [0.1, 0.2], SparseVector(indices=[1], values=[0.5]), uuid.uuid4()
        )

    assert failures.labels.call_count == 2
    assert "Dense search failed" in caplog.text
    assert "Sparse search failed" in caplog.text


@pytest.mark.asyncio
async def test_retriever_passes_child_text_to_generator_context(retriever, mock_qdrant):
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

    assert "Краткий child-чанк для поиска" in context
    assert "Полный родительский контекст" not in context


@pytest.mark.asyncio
async def test_retriever_promotes_exact_query_terms_before_context_truncation(
    retriever, mock_qdrant
):
    tenant_id = uuid.uuid4()
    unrelated = ScoredPoint(
        id="unrelated",
        version=1,
        score=0.9,
        payload={
            "document_id": str(uuid.uuid4()),
            "tenant_id": str(tenant_id),
            "text": "Обычный выход на смену и набор сотрудников.",
        },
    )
    relevant = ScoredPoint(
        id="relevant",
        version=1,
        score=0.4,
        payload={
            "document_id": str(uuid.uuid4()),
            "tenant_id": str(tenant_id),
            "text": "Эвакуация раненого в ближайшее укрытие.",
        },
    )

    async def query_points(**kwargs):
        if kwargs["using"] == "dense":
            return MagicMock(points=[unrelated, relevant])
        return MagicMock(points=[unrelated])

    mock_qdrant.query_points.side_effect = query_points

    with patch("eka.core.rag.retriever.get_qdrant", return_value=mock_qdrant):
        chunks = await retriever.retrieve("как проводить эвакуацию", tenant_id)

    assert "Эвакуация раненого" in chunks[0].text
    context, _ = prepare_generation_context(chunks)
    assert "Эвакуация раненого" in context


def test_prepare_generation_context_uses_retrieved_child_text(retriever):
    """
    Контекст должен содержать найденный child-чанк, а не весь parent_text.
    """
    tenant_id = uuid.uuid4()
    chunks = [
        RetrievedChunk(
            chunk_id="child_1",
            document_id=uuid.uuid4(),
            tenant_id=tenant_id,
            text="Краткий child-чанк для поиска",
            score=0.95,
            metadata={"parent_id": "parent_123"},
            parent_text="Полный родительский контекст с подробным описанием.",
        )
    ]

    context_str, unique_chunks = prepare_generation_context(chunks, max_context_length=4000)

    assert "Краткий child-чанк для поиска" in context_str
    assert "Полный родительский контекст" not in context_str
    assert len(unique_chunks) == 1


def test_prepare_generation_context_can_use_parent_context_without_duplicates():
    tenant_id = uuid.uuid4()
    document_id = uuid.uuid4()
    chunks = [
        RetrievedChunk(
            chunk_id="child_1",
            document_id=document_id,
            tenant_id=tenant_id,
            text="Relevant child 1",
            score=0.95,
            metadata={"parent_id": "parent_1"},
            parent_text="Parent context with both relevant facts.",
        ),
        RetrievedChunk(
            chunk_id="child_2",
            document_id=document_id,
            tenant_id=tenant_id,
            text="Relevant child 2",
            score=0.9,
            metadata={"parent_id": "parent_1"},
            parent_text="Parent context with both relevant facts.",
        ),
    ]

    context, included = prepare_generation_context(
        chunks,
        include_parent_context=True,
    )

    assert "Parent context with both relevant facts." in context
    assert context.count("Parent context with both relevant facts.") == 1
    assert "Relevant child 1" not in context
    assert len(included) == 1


def test_prepare_generation_context_keeps_distinct_children_of_same_parent(retriever):
    """
    Разные найденные child-чанки одного parent могут содержать разные сведения,
    поэтому оба добавляются, пока позволяет лимит контекста.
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
            parent_text="Родительский текст",
        ),
        RetrievedChunk(
            chunk_id="child_2",
            document_id=doc_id,
            tenant_id=tenant_id,
            text="Child 2",
            score=0.85,
            metadata={"parent_id": "parent_123"},  # Тот же parent
            parent_text="Родительский текст",
        ),
    ]

    context_str, unique_chunks = prepare_generation_context(chunks, max_context_length=4000)

    assert "Child 1" in context_str
    assert "Child 2" in context_str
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
            text="A" * 3000,
            score=0.9,
            metadata={"parent_id": "p1"},
            parent_text=large_text,
        ),
        RetrievedChunk(
            chunk_id="2",
            document_id=doc_id,
            tenant_id=tenant_id,
            text="B" * 3000,
            score=0.8,
            metadata={"parent_id": "p2"},
            parent_text="B" * 3000,
        ),
    ]

    # Второй child-чанк не помещается в оставшийся лимит.
    context_str, unique_chunks = prepare_generation_context(chunks, max_context_length=3500)

    assert "A" * 3000 in context_str
    assert "B" * 100 in context_str
    assert "B" * 3000 not in context_str
    assert len(context_str) <= 3500
    assert len(unique_chunks) == 2


def test_prepare_generation_context_ignores_oversized_parent_text(retriever):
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

    assert "Короткий child" in context_str
    assert "A" * 50 not in context_str
    assert len(context_str) <= 1000
    assert len(unique_chunks) == 1


def test_prepare_generation_context_truncates_oversized_child(retriever):
    chunk = RetrievedChunk(
        chunk_id="1",
        document_id=uuid.uuid4(),
        tenant_id=uuid.uuid4(),
        text="C" * 1500,
        score=0.9,
        metadata={"parent_id": "p1"},
        parent_text="A" * 5000,
    )

    context_str, unique_chunks = prepare_generation_context([chunk], max_context_length=1000)

    assert context_str.startswith("[Фрагмент 1]\n")
    assert 0 < len(context_str) <= 1000
    assert len(unique_chunks) == 1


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

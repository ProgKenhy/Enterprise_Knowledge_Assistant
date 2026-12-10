import uuid
from unittest.mock import AsyncMock, Mock

import pytest

from eka.core.rag.retriever import RetrievedChunk
from eval.answers.generate import run
from eval.answers.judge import summarize


def test_summarize_generation_metrics():
    records = [
        {
            "answerable": True,
            "answer": "Подтверждённый ответ.",
            "judge": {"faithful": True, "correct": 2, "unsupported_claims": []},
        },
        {
            "answerable": True,
            "answer": "В документах нет ответа",
            "judge": {"faithful": True, "correct": 0, "unsupported_claims": []},
        },
        {
            "answerable": False,
            "answer": "В документах нет ответа",
            "judge": {"faithful": True, "correct": 2, "unsupported_claims": []},
        },
    ]

    metrics = summarize(records)

    assert metrics["n"] == 3
    assert metrics["faithful_rate"] == 1
    assert metrics["average_correct"] == pytest.approx(4 / 3)
    assert metrics["correct_refusal_rate"] == 1
    assert metrics["false_refusal_rate"] == 0.5


@pytest.mark.asyncio
async def test_run_generation_saves_real_context():
    tenant_id = uuid.uuid4()
    document_id = uuid.uuid4()
    chunk = RetrievedChunk(
        chunk_id="chunk-1",
        document_id=document_id,
        tenant_id=tenant_id,
        text="Подтверждающий текст.",
        score=0.9,
    )
    retriever = Mock()
    retriever.retrieve = AsyncMock(return_value=[chunk])
    generator = Mock()
    generator.format_context.return_value = "[Фрагмент 1]\nПодтверждающий текст."
    generator.generate = AsyncMock(return_value="Ответ.")
    dataset = [
        {
            "id": "q1",
            "split": "dev",
            "question": "Вопрос?",
            "answerable": True,
            "source": "source.pdf",
            "reference_answer": "Ответ.",
        }
    ]

    records = await run(retriever, generator, dataset, tenant_id, "hybrid")

    assert records[0]["context"] == "[Фрагмент 1]\nПодтверждающий текст."
    assert records[0]["answer"] == "Ответ."
    retriever.retrieve.assert_awaited_once_with("Вопрос?", tenant_id, mode="hybrid")

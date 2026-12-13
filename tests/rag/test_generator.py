import json
import uuid
from unittest.mock import MagicMock, patch

import pytest
import requests

from eka.core.rag.generator import (
    ANSWER_PROMPT_VERSION,
    LLMProviderError,
    LLMProviderTimeoutError,
    OpenAIGenerator,
)
from eka.core.rag.retriever import RetrievedChunk


@pytest.fixture
def mock_chunks():
    tenant_id = uuid.uuid4()
    return [
        RetrievedChunk(
            chunk_id="1",
            document_id=uuid.uuid4(),
            tenant_id=tenant_id,
            text="Секретный документ отдела А",
            score=0.9,
            metadata={},
        )
    ]


@pytest.fixture
def generator():
    """Создаёт генератор с тестовыми настройками."""
    with patch("eka.core.rag.generator.settings") as mock_settings:
        mock_settings.LLM_PROVIDER = "openrouter"
        mock_settings.LLM_MODEL = "test-model"
        mock_settings.OPENAI_API_KEY = "sk-test-key"
        mock_settings.OPENAI_BASE_URL = "https://test.api/v1"
        mock_settings.LLM_TEMPERATURE = 0.25
        mock_settings.LLM_MAX_TOKENS = 2048
        mock_settings.LLM_TIMEOUT_SECONDS = 45
        yield OpenAIGenerator()


# ==============================================================================
# Тесты обычной генерации
# ==============================================================================


@pytest.mark.asyncio
async def test_generate_handles_empty_context(generator):
    """Если chunks пустой, генератор должен вернуть сообщение об отсутствии информации."""
    answer = await generator.generate("Вопрос", [])
    assert answer == "В документах нет ответа"
    assert ANSWER_PROMPT_VERSION == "answer_v1"


@pytest.mark.asyncio
async def test_generate_calls_api_with_correct_payload(generator, mock_chunks):
    """Проверяем, что запрос к API формируется правильно."""
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "choices": [{"message": {"content": "Ответ на основе контекста"}}]
    }

    with patch("eka.core.rag.generator.requests.post", return_value=mock_response) as mock_post:
        answer = await generator.generate("Какой документ?", mock_chunks)

        assert answer == "Ответ на основе контекста"

        # Проверяем, что запрос был сделан
        assert mock_post.called
        call_args = mock_post.call_args

        # Проверяем URL
        assert call_args.kwargs["url"] == "https://test.api/v1/chat/completions"

        # Проверяем заголовки
        headers = call_args.kwargs["headers"]
        assert headers["Authorization"] == "Bearer sk-test-key"
        assert headers["Content-Type"] == "application/json"

        # Проверяем payload
        payload = json.loads(call_args.kwargs["data"])
        assert payload["model"] == "test-model"
        assert payload["temperature"] == 0.25
        assert payload["max_tokens"] == 2048
        assert payload["stream"] is False
        assert call_args.kwargs["timeout"] == 45

        # Проверяем messages
        messages = payload["messages"]
        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"

        # Проверяем, что контекст включён в user message
        user_content = messages[1]["content"]
        assert "Секретный документ отдела А" in user_content
        assert "Какой документ?" in user_content


@pytest.mark.asyncio
async def test_generate_system_prompt_allows_grounded_assessments(generator, mock_chunks):
    """System prompt должен разрешать обоснованные выводы и ограничивать неподтверждённые факты."""
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"choices": [{"message": {"content": "Ответ"}}]}

    with patch("eka.core.rag.generator.requests.post", return_value=mock_response) as mock_post:
        await generator.generate("Вопрос", mock_chunks)

        # Получаем payload из вызова
        call_args = mock_post.call_args
        payload = json.loads(call_args.kwargs["data"])
        system_message = payload["messages"][0]["content"]
        # Проверяем, что system prompt содержит ограничения
        assert "обоснованный вывод" in system_message
        assert "В документах нет ответа" in system_message
        assert "не добавляй неподтверждённые факты" in system_message.lower()
        assert "контекст" in system_message.lower()


@pytest.mark.asyncio
async def test_generate_handles_api_error(generator, mock_chunks):
    """HTTP-ошибка провайдера должна выйти из генератора исключением."""
    mock_response = MagicMock()
    mock_response.status_code = 500
    mock_response.text = "Internal Server Error"

    with patch("eka.core.rag.generator.requests.post", return_value=mock_response):
        with pytest.raises(LLMProviderError, match="HTTP 500"):
            await generator.generate("Вопрос", mock_chunks)


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout_error", [requests.ConnectTimeout, requests.ReadTimeout])
async def test_generate_raises_provider_timeout(generator, mock_chunks, caplog, timeout_error):
    with patch(
        "eka.core.rag.generator.requests.post",
        side_effect=timeout_error("request timed out"),
    ):
        with pytest.raises(LLMProviderTimeoutError, match="timed out"):
            await generator.generate("Вопрос", mock_chunks)

    assert timeout_error.__name__ in caplog.text


@pytest.mark.asyncio
async def test_generate_reports_empty_provider_content(generator, mock_chunks):
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "choices": [{"message": {"content": None}, "finish_reason": "stop"}]
    }

    with patch("eka.core.rag.generator.requests.post", return_value=mock_response):
        with pytest.raises(LLMProviderError, match="empty content"):
            await generator.generate("Вопрос", mock_chunks)


# ==============================================================================
# Тесты стриминга
# ==============================================================================


@pytest.mark.asyncio
async def test_generate_stream_handles_empty_context(generator):
    """Если chunks пустой, стрим должен вернуть сообщение об отсутствии информации."""
    tokens = [token async for token in generator.generate_stream("Вопрос", [])]
    full_text = "".join(tokens)
    assert full_text == "В документах нет ответа"


@pytest.mark.asyncio
async def test_generate_stream_yields_tokens(generator, mock_chunks):
    """Стрим должен возвращать токены по мере поступления."""
    # Мокаем response с SSE-данными
    # Используем .encode('utf-8') для преобразования unicode-строк в bytes
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.iter_lines.return_value = [
        'data: {"choices": [{"delta": {"content": "Привет"}}]}'.encode(),
        b'data: {"choices": [{"delta": {"content": "!"}}]}',
        b"data: [DONE]",
    ]

    with patch("eka.core.rag.generator.requests.post", return_value=mock_response) as mock_post:
        tokens = [token async for token in generator.generate_stream("Вопрос", mock_chunks)]

        assert len(tokens) == 2
        assert tokens[0] == "Привет"
        assert tokens[1] == "!"
        assert mock_post.call_args.kwargs["timeout"] == 45


@pytest.mark.asyncio
async def test_generate_stream_handles_api_error(generator, mock_chunks):
    """HTTP-ошибка провайдера должна выйти из генератора исключением."""
    mock_response = MagicMock()
    mock_response.status_code = 500
    mock_response.text = "Internal Server Error"

    with patch("eka.core.rag.generator.requests.post", return_value=mock_response):
        with pytest.raises(LLMProviderError, match="HTTP 500"):
            _ = [token async for token in generator.generate_stream("Вопрос", mock_chunks)]


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout_error", [requests.ConnectTimeout, requests.ReadTimeout])
async def test_generate_stream_raises_provider_timeout(
    generator, mock_chunks, caplog, timeout_error
):
    with patch(
        "eka.core.rag.generator.requests.post",
        side_effect=timeout_error("request timed out"),
    ):
        with pytest.raises(LLMProviderTimeoutError, match="timed out"):
            _ = [token async for token in generator.generate_stream("Вопрос", mock_chunks)]

    assert timeout_error.__name__ in caplog.text


@pytest.mark.asyncio
async def test_generate_stream_rejects_malformed_sse(generator, mock_chunks):
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.iter_lines.return_value = [b"data: {not valid json"]

    with patch("eka.core.rag.generator.requests.post", return_value=mock_response):
        with pytest.raises(LLMProviderError, match="malformed SSE JSON"):
            _ = [token async for token in generator.generate_stream("Вопрос", mock_chunks)]


# ==============================================================================
# Тесты инициализации
# ==============================================================================


def test_generator_raises_on_missing_api_key():
    """Генератор должен поднять ошибку, если API-ключ не задан."""
    with patch("eka.core.rag.generator.settings") as mock_settings:
        mock_settings.LLM_MODEL = "test-model"
        mock_settings.LLM_PROVIDER = "openrouter"
        mock_settings.OPENAI_API_KEY = ""
        mock_settings.OPENAI_BASE_URL = "https://test.api/v1"

        with pytest.raises(ValueError, match="OPENAI_API_KEY не задан"):
            OpenAIGenerator()


def test_ollama_does_not_require_api_key():
    """Ollama не требует API-ключа и не получает заголовок Authorization."""
    with patch("eka.core.rag.generator.settings") as mock_settings:
        mock_settings.LLM_MODEL = "qwen2.5:7b"
        mock_settings.LLM_PROVIDER = "ollama"
        mock_settings.OPENAI_API_KEY = None
        mock_settings.OPENAI_BASE_URL = "http://localhost:11434/v1"

        generator = OpenAIGenerator()

    assert "Authorization" not in generator._get_headers()


@pytest.mark.asyncio
@pytest.mark.parametrize("host", ["api.shupp.ru", "api.shugg.ru"])
async def test_shupp_omits_unsupported_options(generator, mock_chunks, host):
    generator.base_url = f"https://{host}/v1"
    with patch.object(generator, "_sync_complete", return_value='{"sufficient":true}') as complete:
        await generator.complete("JSON", "Вопрос", json_mode=True)
    for payload in (
        complete.call_args.args[0],
        generator._build_payload("Вопрос", mock_chunks),
        generator._build_payload("Вопрос", mock_chunks, stream=True),
    ):
        assert "temperature" not in payload
        assert "response_format" not in payload

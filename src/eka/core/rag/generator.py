import asyncio
import json
import logging
import queue
import threading
from collections.abc import AsyncGenerator

import requests

from eka.config import get_settings
from eka.core.rag.retriever import RetrievedChunk, prepare_generation_context

logger = logging.getLogger(__name__)
settings = get_settings()

SYSTEM_PROMPT = """Ты — полезный AI-ассистент для вопросов по корпоративным документам.

ПРАВИЛА:
1. Используй контекст как источник фактов. Не требуй дословного совпадения: сопоставляй связанные
   сведения и делай осторожные логические выводы.
2. Если пользователь просит мнение, оценку или сравнение, дай обоснованный вывод по контексту.
   Назови критерий оценки и отдели свой вывод от фактов документа.
3. Если контекст отвечает частично, изложи подтверждаемую часть и укажи, чего не хватает.
   Не отказывайся от всего ответа из-за неполных данных.
4. Фразу «В предоставленных документах нет информации для ответа на этот вопрос» используй
   только если в контексте нет относящихся к вопросу сведений. Не используй её лишь потому, что
   ответ или оценка не приведены в документе готовой формулировкой.
5. Не добавляй неподтверждённые факты и не представляй собственный вывод как факт документа.
6. Отвечай кратко, структурированно и на языке вопроса."""

_SENTINEL = object()  # маркер конца стрима


class OpenAIGenerator:
    def __init__(self):
        self.model = settings.LLM_MODEL
        self.api_key = settings.OPENAI_API_KEY
        self.base_url = settings.OPENAI_BASE_URL or "https://openrouter.ai/api/v1"

        if settings.LLM_PROVIDER != "ollama" and not self.api_key:
            raise ValueError("OPENAI_API_KEY не задан")

        logger.info(
            "LLM Generator initialized: model=%s, base_url=%s",
            self.model,
            self.base_url,
        )

    def _get_headers(self) -> dict:
        headers = {
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:8000",
            "X-Title": "Enterprise Knowledge Assistant",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _format_context(self, chunks: list[RetrievedChunk]) -> str:
        if not chunks:
            return "Контекст не найден."

        context_str, _ = prepare_generation_context(chunks)

        return context_str if context_str else "Контекст не найден."

    def _build_payload(
        self, query: str, chunks: list[RetrievedChunk], stream: bool = False
    ) -> dict:
        context = self._format_context(chunks)
        context_length = 0 if context == "Контекст не найден." else len(context)
        logger.info(
            "Prepared LLM input: model=%s chunks=%d context_chars=%d",
            self.model,
            len(chunks),
            context_length,
        )
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Контекст:\n{context}\n\nВопрос: {query}",
                },
            ],
            "temperature": settings.LLM_TEMPERATURE,
            "max_tokens": settings.LLM_MAX_TOKENS,
            "stream": stream,
        }
        # Включаем reasoning для моделей, которые его поддерживают
        if "nex-n2-pro" in self.model or "reasoning" in self.model.lower():
            payload["reasoning"] = {"enabled": True}
        return payload

    # ──────────────────────────────────────────────
    # Обычная генерация
    # ──────────────────────────────────────────────

    def _sync_generate(self, query: str, chunks: list[RetrievedChunk]) -> str:
        response = requests.post(
            url=f"{self.base_url}/chat/completions",
            headers=self._get_headers(),
            data=json.dumps(self._build_payload(query, chunks, stream=False)),
            timeout=60,
        )
        if response.status_code != 200:
            logger.error("LLM error %s: %s", response.status_code, response.text[:300])
            raise RuntimeError(f"LLM error {response.status_code}: {response.text[:200]}")

        result = response.json()
        choices = result.get("choices", [])
        if not choices:
            raise RuntimeError("LLM returned no choices")

        choice = choices[0]
        message = choice.get("message") or {}
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            return content

        finish_reason = choice.get("finish_reason", "unknown")
        logger.error(
            "LLM returned empty content: model=%s finish_reason=%s message_fields=%s",
            self.model,
            finish_reason,
            sorted(message.keys()),
        )
        raise RuntimeError(f"LLM returned empty content (finish_reason={finish_reason})")

    async def generate(self, query: str, chunks: list[RetrievedChunk]) -> str:
        if not chunks:
            return "В предоставленных документах нет информации для ответа на ваш вопрос."
        try:
            return await asyncio.to_thread(self._sync_generate, query, chunks)
        except Exception as e:
            logger.error("Ошибка генерации: %s", e)
            return f"Ошибка LLM: {e}"

    # ──────────────────────────────────────────────
    # Стриминг через очередь
    # ──────────────────────────────────────────────

    def _stream_into_queue(
        self, query: str, chunks: list[RetrievedChunk], token_queue: queue.Queue
    ) -> None:
        """
        Запускается в отдельном потоке.
        Читает SSE-ответ и кладёт каждый токен в очередь по мере поступления.
        В конце кладёт _SENTINEL — сигнал что стрим завершён.
        """
        try:
            response = requests.post(
                url=f"{self.base_url}/chat/completions",
                headers=self._get_headers(),
                data=json.dumps(self._build_payload(query, chunks, stream=True)),
                stream=True,
                timeout=60,
            )
            if response.status_code != 200:
                raise RuntimeError(
                    f"LLM stream error {response.status_code}: {response.text[:200]}"
                )

            for line in response.iter_lines():
                if not line:
                    continue
                line_str = line.decode("utf-8")
                if not line_str.startswith("data: "):
                    continue
                data = line_str[6:]
                if data.strip() == "[DONE]":
                    break
                try:
                    chunk_data = json.loads(data)
                    content = chunk_data["choices"][0].get("delta", {}).get("content")
                    if content:
                        token_queue.put(content)  # токен сразу попадает в очередь
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue
        except Exception as e:
            token_queue.put(e)  # ошибку тоже передаём через очередь
        finally:
            token_queue.put(_SENTINEL)  # всегда сигнализируем конец

    async def generate_stream(
        self, query: str, chunks: list[RetrievedChunk]
    ) -> AsyncGenerator[str, None]:
        if not chunks:
            yield "В предоставленных документах нет информации."
            return

        token_queue: queue.Queue = queue.Queue()

        # Запускаем блокирующий стрим в отдельном потоке
        thread = threading.Thread(
            target=self._stream_into_queue,
            args=(query, chunks, token_queue),
            daemon=True,
        )
        thread.start()

        # Читаем токены из очереди по мере поступления
        while True:
            # asyncio.to_thread чтобы не блокировать event loop на queue.get()
            token = await asyncio.to_thread(token_queue.get)

            if token is _SENTINEL:
                break
            if isinstance(token, Exception):
                logger.error("Ошибка стриминга: %s", token)
                yield f"\n\n❌ Ошибка: {token}"
                break

            yield token

    async def close(self) -> None:
        """requests не требует явного закрытия, метод нужен для lifespan."""
        pass

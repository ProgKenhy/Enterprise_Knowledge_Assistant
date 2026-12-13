import asyncio
import json
import logging
import queue
import threading
from collections.abc import AsyncGenerator

import requests

from eka.config import get_settings
from eka.core.chat_options import chat_options
from eka.core.rag.retriever import RetrievedChunk, prepare_generation_context

logger = logging.getLogger(__name__)
settings = get_settings()

ANSWER_PROMPT_VERSION = "answer_v1"
SYSTEM_PROMPT = """Ты — полезный AI-ассистент для вопросов по корпоративным документам.

ПРАВИЛА:
1. Используй контекст как источник фактов. Не требуй дословного совпадения: сопоставляй связанные
   сведения и делай осторожные логические выводы.
2. Если пользователь просит мнение, оценку или сравнение, дай обоснованный вывод по контексту.
   Назови критерий оценки и отдели свой вывод от фактов документа.
3. Если контекст отвечает частично, изложи подтверждаемую часть и укажи, чего не хватает.
   Не отказывайся от всего ответа из-за неполных данных.
4. Если в контексте нет ответа на вопрос, ответь ровно: "В документах нет ответа".
   Не отказывайся из-за неполной формулировки, если контекст содержит подтверждаемый ответ.
5. Не добавляй неподтверждённые факты и не представляй собственный вывод как факт документа.
6. Отвечай кратко, структурированно и на языке вопроса."""

_SENTINEL = object()  # маркер конца стрима


class LLMProviderError(RuntimeError):
    """Ошибка ответа или соединения с провайдером LLM."""


class LLMProviderTimeoutError(LLMProviderError):
    """Провайдер LLM не ответил вовремя."""


class OpenAIGenerator:
    def __init__(self, include_parent_context: bool = False):
        self.model = settings.LLM_MODEL
        self.api_key = settings.OPENAI_API_KEY
        self.base_url = settings.OPENAI_BASE_URL or "https://openrouter.ai/api/v1"
        self.include_parent_context = include_parent_context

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

    def format_context(self, chunks: list[RetrievedChunk]) -> str:
        if not chunks:
            return "Контекст не найден."

        context_str, _ = prepare_generation_context(
            chunks,
            include_parent_context=self.include_parent_context,
        )

        return context_str if context_str else "Контекст не найден."

    def _format_context(self, chunks: list[RetrievedChunk]) -> str:
        return self.format_context(chunks)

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
            **chat_options(self.base_url, settings.LLM_TEMPERATURE),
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
        return self._sync_complete(self._build_payload(query, chunks, stream=False))

    async def complete(self, system: str, prompt: str, *, json_mode: bool = False) -> str:
        """Run an agent instruction through the configured chat provider."""
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": settings.LLM_MAX_TOKENS,
            "stream": False,
        }
        use_json = json_mode and (
            settings.LLM_PROVIDER in {"openai", "ollama"}
            or self.model == "nvidia/nemotron-3.5-super-vl:free"
        )
        payload.update(chat_options(self.base_url, 0, json_mode=use_json))
        return await asyncio.to_thread(self._sync_complete, payload)

    def _sync_complete(self, payload: dict) -> str:
        try:
            response = requests.post(
                url=f"{self.base_url}/chat/completions",
                headers=self._get_headers(),
                data=json.dumps(payload),
                timeout=settings.LLM_TIMEOUT_SECONDS,
            )
        except requests.Timeout as exc:
            logger.warning("LLM provider request timed out (%s)", type(exc).__name__)
            raise LLMProviderTimeoutError("LLM provider request timed out") from exc
        except requests.RequestException as exc:
            logger.exception("LLM provider request failed")
            raise LLMProviderError("LLM provider request failed") from exc

        if response.status_code != 200:
            logger.error("LLM error %s: %s", response.status_code, response.text[:300])
            raise LLMProviderError(f"LLM provider returned HTTP {response.status_code}")

        try:
            result = response.json()
        except json.JSONDecodeError as exc:
            raise LLMProviderError("LLM provider returned invalid JSON") from exc

        if not isinstance(result, dict):
            raise LLMProviderError("LLM provider returned an invalid response")
        choices = result.get("choices", [])
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise LLMProviderError("LLM provider returned no valid choices")

        choice = choices[0]
        message = choice.get("message") or {}
        if not isinstance(message, dict):
            raise LLMProviderError("LLM provider returned an invalid message")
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
        raise LLMProviderError(f"LLM returned empty content (finish_reason={finish_reason})")

    async def generate(self, query: str, chunks: list[RetrievedChunk]) -> str:
        if not chunks:
            return "В документах нет ответа"
        return await asyncio.to_thread(self._sync_generate, query, chunks)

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
        response = None
        received_done = False
        received_content = False
        try:
            response = requests.post(
                url=f"{self.base_url}/chat/completions",
                headers=self._get_headers(),
                data=json.dumps(self._build_payload(query, chunks, stream=True)),
                stream=True,
                timeout=settings.LLM_TIMEOUT_SECONDS,
            )
            if response.status_code != 200:
                logger.error("LLM stream error %s: %s", response.status_code, response.text[:300])
                raise LLMProviderError(f"LLM provider returned HTTP {response.status_code}")

            for line in response.iter_lines():
                if not line:
                    continue

                try:
                    line_str = line.decode("utf-8") if isinstance(line, bytes) else line
                except UnicodeDecodeError as exc:
                    raise LLMProviderError("LLM provider sent invalid UTF-8 in SSE") from exc

                if line_str.startswith(":") or line_str.startswith(("event:", "id:", "retry:")):
                    continue
                if not line_str.startswith("data:"):
                    continue
                data = line_str[5:].lstrip()
                if data.strip() == "[DONE]":
                    received_done = True
                    break

                try:
                    chunk_data = json.loads(data)
                except json.JSONDecodeError as exc:
                    raise LLMProviderError("LLM provider sent malformed SSE JSON") from exc

                if not isinstance(chunk_data, dict) or "error" in chunk_data:
                    raise LLMProviderError("LLM provider sent an invalid SSE event")

                choices = chunk_data.get("choices")
                if not isinstance(choices, list):
                    raise LLMProviderError("LLM provider sent an invalid SSE choices field")
                if not choices:
                    continue

                choice = choices[0]
                if not isinstance(choice, dict):
                    raise LLMProviderError("LLM provider sent an invalid SSE choice")
                delta = choice.get("delta") or {}
                if not isinstance(delta, dict):
                    raise LLMProviderError("LLM provider sent an invalid SSE delta")
                content = delta.get("content")
                if content is None:
                    continue
                if not isinstance(content, str):
                    raise LLMProviderError("LLM provider sent non-text SSE content")
                if content:
                    token_queue.put(content)
                    received_content = True

            if not received_done:
                raise LLMProviderError("LLM provider SSE stream ended before [DONE]")
            if not received_content:
                raise LLMProviderError("LLM provider SSE stream contained no answer")
        except requests.Timeout as exc:
            logger.warning("LLM provider stream timed out (%s)", type(exc).__name__)
            token_queue.put(LLMProviderTimeoutError("LLM provider stream timed out"))
        except requests.RequestException:
            logger.exception("LLM provider stream request failed")
            token_queue.put(LLMProviderError("LLM provider stream request failed"))
        except LLMProviderError as exc:
            logger.error("LLM stream failed: %s", exc)
            token_queue.put(exc)
        except Exception:
            logger.exception("Unexpected LLM stream failure")
            token_queue.put(LLMProviderError("LLM provider stream processing failed"))
        finally:
            if response is not None:
                response.close()
            token_queue.put(_SENTINEL)  # всегда сигнализируем конец

    async def generate_stream(
        self, query: str, chunks: list[RetrievedChunk]
    ) -> AsyncGenerator[str, None]:
        if not chunks:
            yield "В документах нет ответа"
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
                raise token

            yield token

    async def close(self) -> None:
        """requests не требует явного закрытия, метод нужен для lifespan."""
        pass

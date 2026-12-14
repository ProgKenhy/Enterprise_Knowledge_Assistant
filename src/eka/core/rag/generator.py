import asyncio
import json
import logging
import queue
import threading
from collections.abc import AsyncGenerator
from contextvars import copy_context
from time import perf_counter
from typing import Literal

import requests

from eka import telemetry as tm
from eka.config import get_settings
from eka.core.chat_options import chat_options
from eka.core.rag.retriever import RetrievedChunk, prepare_generation_context
from eka.prompts import VERSIONS, prompt

logger = logging.getLogger(__name__)
settings = get_settings()

ANSWER_PROMPT_VERSION = VERSIONS["answer"]
SYSTEM_PROMPT = prompt("answer")

_SENTINEL = object()  # маркер конца стрима


def grounded_input(question: str, context: str) -> str:
    return json.dumps({"question": question, "context": context}, ensure_ascii=False)


# Hold back only suffixes that may become verbatim policy lines in the next SSE event.
_POLICY_LINES = tuple(
    line.strip()
    for name in ("answer", "grade", "router", "rewrite")
    for line in prompt(name).splitlines()
    if len(line.strip()) >= 40
)
_POLICY_PREFIXES = frozenset(line[:i] for line in _POLICY_LINES for i in range(1, len(line)))
_MAX_PREFIX = max(map(len, _POLICY_PREFIXES))


def _filter_answer(text: str, *, streaming: bool = False) -> tuple[str, str]:
    for line in _POLICY_LINES:
        text = text.replace(line, "[скрыто]")
    if streaming:
        for i in range(min(len(text), _MAX_PREFIX), 0, -1):
            if text[-i:] in _POLICY_PREFIXES:
                return text[:-i], text[-i:]
    return text, ""


class LLMProviderError(RuntimeError):
    """Provider error classified independently of the response text."""

    kind = "invalid_response"

    @classmethod
    def http(cls, status_code: int):
        error = cls(f"LLM provider returned HTTP {status_code}")
        if status_code == 429:
            error.kind = "rate_limit"
        elif status_code >= 500:
            error.kind = "http_5xx"
        elif status_code >= 400:
            error.kind = "http_4xx"
        return error


class LLMConnectionError(LLMProviderError):
    kind = "network"


class LLMProviderTimeoutError(LLMProviderError):
    kind = "timeout"


class OpenAIGenerator:
    def __init__(self, include_parent_context: bool = False):
        self.model = settings.LLM_MODEL
        self.api_key = settings.OPENAI_API_KEY
        self.base_url = settings.OPENAI_BASE_URL or "https://openrouter.ai/api/v1"
        self.include_parent_context = include_parent_context

        if settings.LLM_PROVIDER != "ollama" and not self.api_key:
            raise ValueError("OPENAI_API_KEY не задан")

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
                    "content": grounded_input(query, context),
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

    async def complete(
        self,
        system: str,
        prompt: str,
        *,
        json_mode: bool = False,
        step: Literal["router", "grade", "rewrite"] = "grade",
    ) -> str:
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
        return await asyncio.to_thread(self._sync_complete, payload, step)

    def _sync_complete(self, payload: dict, step: str = "answer") -> str:
        with tm.llm_call(step) as call:
            return self._request(payload, call)

    def _request(self, payload, call):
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
        except requests.RequestException:
            logger.error("LLM connection error")
            raise LLMConnectionError("LLM provider request failed") from None

        if response.status_code != 200:
            logger.error("LLM HTTP %s", response.status_code)
            raise LLMProviderError.http(response.status_code)

        try:
            result = response.json()
        except json.JSONDecodeError as exc:
            raise LLMProviderError("LLM provider returned invalid JSON") from exc

        if not isinstance(result, dict):
            raise LLMProviderError("LLM provider returned an invalid response")
        call["usage"] = result.get("usage")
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

        raise LLMProviderError("LLM returned empty content")

    async def generate(self, query: str, chunks: list[RetrievedChunk]) -> str:
        if not chunks:
            return "В документах нет ответа"
        answer = await asyncio.to_thread(self._sync_generate, query, chunks)
        return _filter_answer(answer)[0]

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
            with tm.llm_call("answer") as call:
                try:
                    self._read_stream(query, chunks, token_queue, call)
                except requests.Timeout as exc:
                    logger.warning("LLM provider stream timed out (%s)", type(exc).__name__)
                    raise LLMProviderTimeoutError("LLM provider stream timed out") from None
                except requests.RequestException:
                    raise LLMConnectionError("LLM provider stream request failed") from None
        except LLMProviderError as exc:
            token_queue.put(exc)
        except Exception:
            token_queue.put(LLMProviderError("LLM provider stream processing failed"))
        finally:
            token_queue.put(_SENTINEL)

    def _read_stream(self, query, chunks, token_queue, call):
        started = perf_counter()
        received_done = False
        received_content = False
        pending = ""
        response = requests.post(
            url=f"{self.base_url}/chat/completions",
            headers=self._get_headers(),
            data=json.dumps(self._build_payload(query, chunks, stream=True)),
            stream=True,
            timeout=settings.LLM_TIMEOUT_SECONDS,
        )
        try:
            if response.status_code != 200:
                logger.error("LLM stream HTTP %s", response.status_code)
                raise LLMProviderError.http(response.status_code)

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

                if isinstance(chunk_data.get("usage"), dict):
                    # Some providers split cumulative usage across SSE events.
                    call["usage"] = {**(call["usage"] or {}), **chunk_data["usage"]}
                    if "choices" not in chunk_data:
                        continue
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
                    if not received_content:
                        tm.TTFT.observe(perf_counter() - started)
                    visible, pending = _filter_answer(pending + content, streaming=True)
                    if visible:
                        token_queue.put(visible)
                    received_content = True

            if not received_done:
                raise LLMProviderError("LLM provider SSE stream ended before [DONE]")
            if pending:
                token_queue.put(pending)
            if not received_content:
                raise LLMProviderError("LLM provider SSE stream contained no answer")
        finally:
            response.close()

    async def generate_stream(
        self, query: str, chunks: list[RetrievedChunk]
    ) -> AsyncGenerator[str, None]:
        if not chunks:
            yield "В документах нет ответа"
            return

        token_queue: queue.Queue = queue.Queue()

        # Запускаем блокирующий стрим в отдельном потоке
        thread = threading.Thread(
            target=copy_context().run,
            args=(self._stream_into_queue, query, chunks, token_queue),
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

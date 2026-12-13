#!/usr/bin/env python3
"""Generate reviewable question candidates from production-equivalent child chunks."""

import argparse
import asyncio
import json
import os
import random
import re
import sys
import time
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from eka.core.chat_options import chat_options  # noqa: E402
from eval.env import load_eval_env  # noqa: E402

PROMPT = """Ты составляешь тест для RAG-системы. Ниже фрагмент документа.
Придумай ОДИН вопрос, на который можно ответить только по этому фрагменту.
Не копируй слова из текста в вопрос: перефразируй, как спросил бы обычный человек.
Выбери одно предложение из пронумерованного списка как evidence.
Верни только JSON: {"question": "...", "evidence_sentence": 1, "reference_answer": "..."}

Предложения фрагмента:
{sentences}"""
SOURCE_TYPES = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".html": "html",
    ".htm": "html",
    ".md": "markdown",
    ".txt": "markdown",
}
MAX_RATE_LIMIT_RETRIES = 4


async def load_child_chunks(corpus_dir: Path) -> dict[str, list[tuple[int, str]]]:
    from eka.core.indexing.loaders import get_loader
    from eka.core.indexing.splitters.hierarchical import HierarchicalSplitter

    splitter = HierarchicalSplitter(
        parent_chunk_size=1500,
        child_chunk_size=400,
        child_overlap=50,
    )
    chunks_by_source: dict[str, list[tuple[int, str]]] = {}
    for path in sorted(corpus_dir.iterdir(), key=lambda item: item.name.casefold()):
        source_type = SOURCE_TYPES.get(path.suffix.lower())
        if not path.is_file() or source_type is None:
            continue
        raw_document = await get_loader(source_type).load(str(path))
        chunks = splitter.split(raw_document.text, {"source": path.name})
        children = [
            (int(chunk.metadata["child_index"]), chunk.text)
            for chunk in chunks
            if chunk.chunk_type == "child"
        ]
        if children:
            chunks_by_source[path.name] = children
    if not chunks_by_source:
        raise ValueError(f"No child chunks produced from {corpus_dir}")
    return chunks_by_source


def sample_balanced_chunks(
    chunks_by_source: dict[str, list[tuple[int, str]]], count: int, seed: int
) -> list[tuple[str, int, str]]:
    rng = random.Random(seed)
    remaining: dict[str, list[tuple[int, str]]] = {}
    for source, chunks in chunks_by_source.items():
        shuffled = chunks.copy()
        rng.shuffle(shuffled)
        remaining[source] = shuffled

    selected: list[tuple[str, int, str]] = []
    sources = list(remaining)
    while len(selected) < count:
        rng.shuffle(sources)
        added = False
        for source in sources:
            if remaining[source] and len(selected) < count:
                child_index, text = remaining[source].pop()
                selected.append((source, child_index, text))
                added = True
        if not added:
            break
    return selected


def _request_candidate(
    api_root: str,
    model: str,
    api_key: str,
    prompt: str,
    timeout: int,
    json_mode: bool = False,
) -> dict[str, Any]:
    for retry_number in range(MAX_RATE_LIMIT_RETRIES + 1):
        request_body: dict[str, Any] = {
            "model": model,
            **chat_options(api_root, 0.2, json_mode=json_mode),
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
        }
        response = requests.post(
            f"{api_root.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json=request_body,
            timeout=timeout,
        )
        if response.status_code != 429:
            break
        if retry_number == MAX_RATE_LIMIT_RETRIES:
            response.raise_for_status()

        retry_after = response.headers.get("Retry-After")
        try:
            delay = float(retry_after) if retry_after else 0
        except ValueError:
            try:
                retry_time = parsedate_to_datetime(retry_after)
                if retry_time.tzinfo is None:
                    retry_time = retry_time.replace(tzinfo=UTC)
                delay = max(0, (retry_time - datetime.now(UTC)).total_seconds())
            except (TypeError, ValueError, OverflowError):
                delay = 0
        if delay <= 0:
            delay = min(2 ** (retry_number + 1), 30)

        print(
            f"LLM rate limit (429); retry {retry_number + 1}/"
            f"{MAX_RATE_LIMIT_RETRIES} in {delay:g}s.",
            file=sys.stderr,
            flush=True,
        )
        time.sleep(delay)

    response.raise_for_status()
    response_data: Any = response.json()
    if not isinstance(response_data, dict):
        raise ValueError("LLM returned an invalid response object")
    choices = response_data.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ValueError("LLM response has no choices")
    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, dict):
        raise ValueError("LLM response has no message object")
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        message_fields = ", ".join(sorted(message))
        finish_reason = choice.get("finish_reason", "unknown")
        raise ValueError(
            "LLM returned empty/non-text content "
            f"(finish_reason={finish_reason}, message_fields={message_fields or 'none'}); "
            "try --json-mode and verify the configured model supports JSON output"
        )
    try:
        candidate: Any = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"LLM content is not a JSON object (length={len(content)} chars); "
            "try --json-mode or use a model that follows the JSON-only instruction"
        ) from exc
    if not isinstance(candidate, dict):
        raise ValueError("LLM response JSON must be an object")
    question = candidate.get("question")
    reference_answer = candidate.get("reference_answer")
    evidence_sentence = candidate.get("evidence_sentence")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("LLM response must contain a non-empty question")
    if not isinstance(reference_answer, str) or not reference_answer.strip():
        raise ValueError("LLM response must contain a non-empty reference_answer")
    if not isinstance(evidence_sentence, int) or isinstance(evidence_sentence, bool):
        raise ValueError("LLM response evidence_sentence must be an integer")
    return {
        "question": question.strip(),
        "evidence_sentence": evidence_sentence,
        "reference_answer": reference_answer.strip(),
    }


def split_chunk_sentences(chunk: str) -> list[str]:
    return [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", chunk) if sentence.strip()]


def generate_candidate(
    api_root: str,
    model: str,
    api_key: str,
    chunk: str,
    timeout: int,
    json_mode: bool = False,
) -> dict[str, str]:
    sentences = split_chunk_sentences(chunk)
    if not sentences:
        raise ValueError("Source chunk contains no sentences")
    numbered_sentences = "\n".join(
        f"{index}. {sentence}" for index, sentence in enumerate(sentences, start=1)
    )
    candidate = _request_candidate(
        api_root,
        model,
        api_key,
        PROMPT.replace("{sentences}", numbered_sentences),
        timeout,
        json_mode,
    )
    sentence_index = candidate["evidence_sentence"]
    if not 1 <= sentence_index <= len(sentences):
        raise ValueError(f"LLM evidence_sentence must be between 1 and {len(sentences)}")
    return {
        "question": candidate["question"],
        "evidence": sentences[sentence_index - 1],
        "reference_answer": candidate["reference_answer"],
    }


def load_existing_candidates(
    path: Path,
) -> tuple[int, set[str], set[tuple[str, int]], set[str]]:
    if not path.exists():
        return 0, set(), set(), set()

    candidate_ids: set[str] = set()
    processed_chunks: set[tuple[str, int]] = set()
    seen_questions: set[str] = set()
    count = 0
    with path.open(encoding="utf-8") as candidates_file:
        for line_number, line in enumerate(candidates_file, start=1):
            if not line.strip():
                continue
            try:
                record: Any = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: candidate must be a JSON object")
            candidate_id = record.get("candidate_id")
            source = record.get("source")
            child_index = record.get("child_index")
            question = record.get("question")
            if (
                not isinstance(candidate_id, str)
                or not isinstance(source, str)
                or not isinstance(child_index, int)
                or not isinstance(question, str)
            ):
                raise ValueError(f"{path}:{line_number}: invalid candidate record")
            candidate_ids.add(candidate_id)
            processed_chunks.add((source, child_index))
            seen_questions.add(re.sub(r"\s+", " ", question).casefold())
            count += 1
    return count, candidate_ids, processed_chunks, seen_questions


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / ".env")
    parser.add_argument("--corpus", type=Path, default=ROOT / "eval" / "corpus")
    parser.add_argument("--output", type=Path, default=ROOT / "eval" / "data" / "candidates.jsonl")
    parser.add_argument(
        "--count",
        type=int,
        default=60,
        help="Number of chunks to sample; rerun with the same options to resume",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument(
        "--json-mode",
        action="store_true",
        help="request a JSON object response (useful for compatible local models)",
    )
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")

    load_eval_env(args.config)
    base_url = os.environ.get("EVAL_LLM_BASE_URL")
    model = os.environ.get("EVAL_LLM_MODEL")
    api_key = os.environ.get("EVAL_LLM_API_KEY")
    missing = [
        name
        for name, value in (
            ("EVAL_LLM_BASE_URL", base_url),
            ("EVAL_LLM_MODEL", model),
            ("EVAL_LLM_API_KEY", api_key),
        )
        if not value
    ]
    if missing:
        parser.error(f"missing environment variable(s): {', '.join(missing)}")
    json_mode = args.json_mode or os.environ.get("EVAL_LLM_JSON_MODE", "").lower() in {
        "1",
        "true",
        "yes",
    }

    print(f"Loading corpus from {args.corpus}...", flush=True)
    chunks_by_source = asyncio.run(load_child_chunks(args.corpus))
    selected = sample_balanced_chunks(chunks_by_source, args.count, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    existing_count, candidate_ids, processed_chunks, seen_questions = load_existing_candidates(
        args.output
    )
    print(
        f"Loaded {sum(map(len, chunks_by_source.values()))} child chunks from "
        f"{len(chunks_by_source)} documents; sampled {len(selected)}. "
        f"Keeping {existing_count} existing candidates.",
        flush=True,
    )
    accepted = 0
    rejected = 0
    with args.output.open("a", encoding="utf-8") as output_file:
        for index, (source, child_index, chunk) in enumerate(selected, start=1):
            if (source, child_index) in processed_chunks:
                print(
                    f"[{index}/{len(selected)}] Keeping existing candidate for "
                    f"{source} child {child_index}.",
                    flush=True,
                )
                continue
            print(
                f"[{index}/{len(selected)}] Requesting candidate for "
                f"{source} child {child_index} (request timeout: {args.timeout}s).",
                flush=True,
            )
            try:
                candidate = generate_candidate(
                    base_url,
                    model,
                    api_key,
                    chunk,
                    args.timeout,
                    json_mode,
                )
            except (ValueError, KeyError, IndexError, json.JSONDecodeError) as exc:
                print(
                    f"Rejected {source} child {child_index}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                rejected += 1
                continue

            normalized_question = re.sub(r"\s+", " ", candidate["question"]).casefold()
            if normalized_question in seen_questions:
                print(
                    f"Rejected duplicate question from {source}",
                    file=sys.stderr,
                    flush=True,
                )
                rejected += 1
                continue
            seen_questions.add(normalized_question)
            candidate_number = existing_count + accepted + 1
            candidate_id = f"candidate-{candidate_number:03d}"
            while candidate_id in candidate_ids:
                candidate_number += 1
                candidate_id = f"candidate-{candidate_number:03d}"
            candidate_ids.add(candidate_id)
            record = {
                "candidate_id": candidate_id,
                **candidate,
                "source": source,
                "child_index": child_index,
                "chunk": chunk,
            }
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            output_file.flush()
            accepted += 1
            print(
                f"[{index}/{len(selected)}] Added {candidate_id} from "
                f"{source} child {child_index}.",
                flush=True,
            )

    print(
        f"Added {accepted} candidates; rejected {rejected}; "
        f"kept {existing_count} existing candidates; "
        f"sampled {len(selected)} chunks across {len(chunks_by_source)} documents. "
        f"Review {args.output} manually before building dataset.jsonl."
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except requests.RequestException as exc:
        print(f"LLM request failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    except (OSError, ValueError) as exc:
        print(f"Candidate generation failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

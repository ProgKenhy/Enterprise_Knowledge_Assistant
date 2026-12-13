#!/usr/bin/env python3
"""Judge answer faithfulness and correctness with a separate LLM."""

import argparse
import datetime as dt
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from eka.core.chat_options import chat_options  # noqa: E402
from eval.env import load_eval_env  # noqa: E402

JUDGE_PROMPT = """Ты проверяешь ответ RAG-системы.
Контекст: {context}
Вопрос: {question}
Ответ: {answer}
Эталон: {reference}

Верни только JSON: {{"faithful": true/false, "unsupported_claims": ["..."], "correct": 0|1|2}}
faithful = true, если каждое утверждение ответа подтверждается контекстом.
correct: 2 = совпадает с эталоном по смыслу, 1 = частично, 0 = неверно."""
REFUSAL = "В документах нет ответа"


def parse_judge_content(content: str) -> dict[str, Any]:
    content = content.strip()
    if content.startswith("```"):
        content = content.removeprefix("```json").removeprefix("```").strip()
        if content.endswith("```"):
            content = content[:-3].strip()
    try:
        parsed = json.loads(content)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    faithful_match = re.search(r'"faithful"\s*:\s*(true|false)', content, re.I)
    correct_match = re.search(r'"correct"\s*:\s*([012])', content)
    if faithful_match and correct_match:
        unsupported: list[str] = []
        unsupported_match = re.search(r'"unsupported_claims"\s*:\s*\[(.*)', content, re.S)
        if unsupported_match:
            unsupported = re.findall(r'"([^"\\]*(?:\\.[^"\\]*)*)"', unsupported_match.group(1))
        return {
            "faithful": faithful_match.group(1).lower() == "true",
            "unsupported_claims": unsupported,
            "correct": int(correct_match.group(1)),
        }
    raise json.JSONDecodeError("No valid judge fields", content, 0)


def read_answers(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    lines = [
        json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()
    ]
    if not lines:
        raise ValueError(f"{path} is empty")
    metadata = lines[0]
    if "dataset_sha256" not in metadata:
        raise ValueError(f"{path} does not start with answer metadata")
    records = lines[1:]
    return metadata, records


def judge_one(
    base_url: str,
    model: str,
    api_key: str,
    record: dict[str, Any],
    timeout: int,
) -> dict[str, Any]:
    prompt = JUDGE_PROMPT.format(
        context=record["context"],
        question=record["question"],
        answer=record["answer"],
        reference=record["reference_answer"] or "Вопрос не имеет ответа в корпусе.",
    )
    judgment: dict[str, Any] | None = None
    last_error: json.JSONDecodeError | None = None
    for attempt in range(2):
        messages = [{"role": "user", "content": prompt}]
        if attempt:
            messages[0]["content"] += (
                "\nПовтор: верни строго валидный JSON без Markdown и пояснений."
            )
        response = requests.post(
            f"{base_url.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
            json={
                "model": model,
                **chat_options(base_url, 0, json_mode=True),
                "messages": messages,
            },
            timeout=timeout,
        )
        response.raise_for_status()
        try:
            data = response.json()
        except requests.JSONDecodeError as exc:
            raise ValueError(
                f"Judge API returned invalid HTTP JSON for {record['id']} "
                f"(status={response.status_code}): {response.text[:300]!r}"
            ) from exc
        content = data["choices"][0]["message"]["content"]
        try:
            judgment = parse_judge_content(content)
            break
        except json.JSONDecodeError as exc:
            last_error = exc
    if judgment is None:
        raise ValueError(
            f"Judge returned invalid JSON for {record['id']}: {last_error}; "
            f"content={content[:300]!r}"
        )
    if not isinstance(judgment.get("faithful"), bool):
        raise ValueError("Judge faithful must be boolean")
    if judgment.get("correct") not in (0, 1, 2):
        raise ValueError("Judge correct must be 0, 1, or 2")
    if not isinstance(judgment.get("unsupported_claims"), list):
        raise ValueError("Judge unsupported_claims must be a list")
    return judgment


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        raise ValueError("No answer records found")
    faithful = sum(bool(record["judge"]["faithful"]) for record in records)
    correct = sum(int(record["judge"]["correct"]) for record in records)
    answerable = [record for record in records if record["answerable"]]
    unanswerable = [record for record in records if not record["answerable"]]
    correct_refusals = sum(REFUSAL in record["answer"] for record in unanswerable)
    false_refusals = sum(REFUSAL in record["answer"] for record in answerable)
    return {
        "n": len(records),
        "faithful_rate": faithful / len(records),
        "average_correct": correct / len(records),
        "correct_refusal_rate": (correct_refusals / len(unanswerable) if unanswerable else None),
        "false_refusal_rate": (false_refusals / len(answerable) if answerable else None),
        "correct_refusals": correct_refusals,
        "unanswerable_n": len(unanswerable),
        "false_refusals": false_refusals,
        "answerable_n": len(answerable),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / ".env")
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "eval" / "results" / "answers" / "answer_v1" / "dev.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "eval" / "results" / "answers" / "answer_v1" / "judged_dev.jsonl",
    )
    parser.add_argument("--timeout", type=int, default=90)
    args = parser.parse_args()

    load_eval_env(args.config)
    base_url = os.environ.get("EVAL_JUDGE_BASE_URL") or os.environ.get("EVAL_LLM_BASE_URL")
    model = os.environ.get("EVAL_JUDGE_MODEL") or os.environ.get("EVAL_LLM_MODEL")
    api_key = os.environ.get("EVAL_JUDGE_API_KEY") or os.environ.get("EVAL_LLM_API_KEY", "")
    missing = [
        name
        for name, value in (
            ("judge base URL", base_url),
            ("judge model", model),
        )
        if not value
    ]
    if missing:
        parser.error(f"missing {' and '.join(missing)}")

    input_path = args.input if args.input.is_absolute() else ROOT / args.input
    output = args.output if args.output.is_absolute() else ROOT / args.output
    metadata, records = read_answers(input_path)
    judged: list[dict[str, Any]] = []
    for record in records:
        judgment = judge_one(base_url, model, api_key, record, args.timeout)
        judged.append({**record, "judge": judgment})

    metadata = {
        **metadata,
        "judged_at": dt.datetime.now(dt.UTC).isoformat(),
        "judge_model": model,
        "judge_temperature": chat_options(base_url, 0).get("temperature"),
    }
    metrics = summarize(judged)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as output_file:
        output_file.write(json.dumps({**metadata, "metrics": metrics}, ensure_ascii=False) + "\n")
        for record in judged:
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Saved judged answers to {output}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, json.JSONDecodeError, requests.RequestException) as exc:
        print(f"Answer judgment failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

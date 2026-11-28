import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from scripts.generate_eval_questions import (
    PROMPT,
    _request_candidate,
    generate_candidate,
    load_existing_candidates,
    sample_balanced_chunks,
)
from scripts.upload_corpus import _read_mapping, _wait_for_indexing
from scripts.validate_eval_dataset import validate_records


class EvalScriptTests(unittest.TestCase):
    def test_prompt_preserves_json_example_and_lists_source_sentences(self):
        sentences = "1. Первая фраза.\n2. Вторая фраза {пример}."

        prompt = PROMPT.replace("{sentences}", sentences)

        self.assertIn('{"question": "...", "evidence_sentence": 1,', prompt)
        self.assertTrue(prompt.endswith(sentences))

    @patch("scripts.generate_eval_questions.requests.post")
    def test_candidate_uses_selected_original_sentence_as_evidence(self, post):
        chunk = "В заявлении укажите срок подачи. Обращение отправьте по почте."
        candidate = {
            "question": "Как передать обращение?",
            "evidence_sentence": 2,
            "reference_answer": "Отправить по почте.",
        }
        response = Mock()
        response.json.return_value = {
            "choices": [{"message": {"content": json.dumps(candidate, ensure_ascii=False)}}]
        }
        post.return_value = response

        result = generate_candidate("https://example.test/v1", "model", "key", chunk, 10)

        self.assertEqual(result["evidence"], "Обращение отправьте по почте.")
        self.assertIn(
            "2. Обращение отправьте по почте.",
            post.call_args.kwargs["json"]["messages"][0]["content"],
        )
        self.assertEqual(post.call_count, 1)

    @patch("scripts.generate_eval_questions.requests.post")
    def test_candidate_rejects_out_of_range_evidence_sentence(self, post):
        response = Mock()
        response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "question": "Как передать обращение?",
                                "evidence_sentence": 3,
                                "reference_answer": "По почте.",
                            },
                            ensure_ascii=False,
                        )
                    }
                }
            ]
        }
        post.return_value = response

        with self.assertRaisesRegex(ValueError, "must be between 1 and 2"):
            generate_candidate(
                "https://example.test/v1",
                "model",
                "key",
                "Первое предложение. Второе предложение.",
                10,
            )

    @patch("scripts.generate_eval_questions.time.sleep")
    @patch("scripts.generate_eval_questions.requests.post")
    def test_request_retries_rate_limit_and_honors_retry_after(self, post, sleep):
        limited_response = Mock(status_code=429, headers={"Retry-After": "3"})
        success_response = Mock(status_code=200)
        success_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "question": "Что требуется?",
                                "evidence_sentence": 1,
                                "reference_answer": "Это требуется.",
                            },
                            ensure_ascii=False,
                        )
                    }
                }
            ]
        }
        post.side_effect = [limited_response, success_response]

        candidate = _request_candidate(
            "https://example.test/v1",
            "model",
            "key",
            "prompt",
            timeout=10,
        )

        self.assertEqual(candidate["evidence_sentence"], 1)
        self.assertEqual(post.call_count, 2)
        sleep.assert_called_once_with(3.0)

    @patch("scripts.generate_eval_questions.requests.post")
    def test_request_can_enable_json_response_format(self, post):
        response = Mock(status_code=200)
        response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "question": "Что требуется?",
                                "evidence_sentence": 1,
                                "reference_answer": "Это требуется.",
                            },
                            ensure_ascii=False,
                        )
                    }
                }
            ]
        }
        post.return_value = response

        _request_candidate(
            "http://localhost:11434/v1",
            "qwen2.5:7b",
            "ollama",
            "prompt",
            timeout=10,
            json_mode=True,
        )

        self.assertEqual(
            post.call_args.kwargs["json"]["response_format"],
            {"type": "json_object"},
        )

    @patch("scripts.generate_eval_questions.requests.post")
    def test_request_reports_empty_content_without_json_decode_traceback(self, post):
        response = Mock(status_code=200)
        response.json.return_value = {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": "", "reasoning": "hidden reasoning"},
                }
            ]
        }
        post.return_value = response

        with self.assertRaisesRegex(ValueError, "empty/non-text content") as error:
            _request_candidate(
                "http://localhost:11434/v1",
                "qwen2.5:7b",
                "ollama",
                "prompt",
                timeout=10,
            )

        self.assertIn("message_fields=content, reasoning", str(error.exception))

    def test_existing_candidates_are_loaded_for_append_and_resume(self):
        existing = {
            "candidate_id": "candidate-004",
            "source": "doc.pdf",
            "child_index": 3,
            "question": "Какой указан срок?",
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "candidates.jsonl"
            path.write_text(json.dumps(existing, ensure_ascii=False) + "\n", encoding="utf-8")

            count, candidate_ids, processed_chunks, seen_questions = load_existing_candidates(path)

        self.assertEqual(count, 1)
        self.assertEqual(candidate_ids, {"candidate-004"})
        self.assertEqual(processed_chunks, {("doc.pdf", 3)})
        self.assertEqual(seen_questions, {"какой указан срок?"})

    def test_sampling_is_reproducible_and_balanced_across_sources(self):
        chunks = {
            "a.pdf": [(index, f"a-{index}") for index in range(10)],
            "b.pdf": [(index, f"b-{index}") for index in range(10)],
            "c.pdf": [(index, f"c-{index}") for index in range(10)],
        }

        selected = sample_balanced_chunks(chunks, count=6, seed=7)
        selected_again = sample_balanced_chunks(chunks, count=6, seed=7)

        self.assertEqual(selected, selected_again)
        self.assertEqual(
            {source: sum(item[0] == source for item in selected) for source in chunks},
            {source: 2 for source in chunks},
        )

    def test_upload_mapping_can_be_loaded_without_a_tenant_override(self):
        mapping = {
            "tenant_id": "tenant-1",
            "documents": {"guide.pdf": "document-1"},
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "document_ids.json"
            path.write_text(json.dumps(mapping), encoding="utf-8")

            tenant_id, documents = _read_mapping(path)

        self.assertEqual(tenant_id, "tenant-1")
        self.assertEqual(documents, {"guide.pdf": "document-1"})

    @patch("scripts.upload_corpus.time.sleep")
    @patch("scripts.upload_corpus.requests.get")
    def test_upload_waits_until_documents_are_indexed(self, get, sleep):
        pending = Mock()
        pending.json.return_value = {"status": "processing"}
        indexed = Mock()
        indexed.json.return_value = {"status": "indexed", "title": "Guide"}
        get.side_effect = [pending, indexed]

        _wait_for_indexing("http://api", {}, {"document-1"}, timeout=10)

        self.assertEqual(get.call_count, 2)
        sleep.assert_called_once_with(3)

    @patch("scripts.upload_corpus.requests.get")
    def test_upload_raises_when_indexing_fails(self, get):
        failed = Mock()
        failed.json.return_value = {
            "status": "failed",
            "indexing_progress": {"error": "Unsupported file"},
        }
        get.return_value = failed

        with self.assertRaisesRegex(RuntimeError, "Unsupported file"):
            _wait_for_indexing("http://api", {}, {"document-1"})

    def test_validation_requires_exact_child_evidence_and_unanswerable_nulls(self):
        records = [
            {
                "id": "q1",
                "split": "dev",
                "question": "Какова длительность?",
                "source": "doc.pdf",
                "evidence": "Период составляет три дня.",
                "reference_answer": "Три дня.",
                "answerable": True,
            },
            {
                "id": "q2",
                "split": "test",
                "question": "Какой указан цвет?",
                "source": None,
                "evidence": None,
                "reference_answer": None,
                "answerable": False,
            },
        ]

        valid_records = validate_records(
            records,
            {"doc.pdf": ["Период составляет три дня."]},
            min_total=2,
            min_unanswerable=1,
        )
        self.assertEqual(valid_records, [])

        records[0]["evidence"] = "Период равен трем дням."
        errors = validate_records(
            records,
            {"doc.pdf": ["Период составляет три дня."]},
            min_total=2,
            min_unanswerable=1,
        )

        self.assertTrue(any("exact substring" in error for error in errors))


if __name__ == "__main__":
    unittest.main()

EVAL_TENANT_ID ?= $(shell python -c "import json; print(json.load(open('eval/data/document_ids.json', encoding='utf-8'))['tenant_id'])")
CHILD_SIZES ?= 400,200,600
TEST_CHILD_SIZES ?=

.PHONY: eval eval-retrieval eval-chunks eval-chunks-test

eval:
	poetry run python -m eval.answers.generate --tenant-id "$(EVAL_TENANT_ID)" --split dev
	poetry run python -m eval.answers.judge

eval-retrieval:
	poetry run python -m eval.retrieval.benchmark --confirm-test-tenant

eval-chunks:
	poetry run python -m eval.chunking.experiments --split dev --child-sizes "$(CHILD_SIZES)"

eval-chunks-test:
	@test -n "$(TEST_CHILD_SIZES)" || (echo "Set TEST_CHILD_SIZES=400,<selected-size>"; exit 1)
	poetry run python -m eval.chunking.experiments --split test --child-sizes "$(TEST_CHILD_SIZES)"

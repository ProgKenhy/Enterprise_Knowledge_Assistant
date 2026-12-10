# Evaluation workspace

Evaluation code, inputs, and outputs are grouped by what they do:

```text
eval/
├── corpus/                 Source documents to index
├── data/                   candidates.jsonl, dataset.jsonl, document_ids.json
├── dataset/                Candidate generation, dataset building/validation, upload
├── retrieval/              Single-mode retrieval and complete retrieval benchmark
├── answers/                Answer generation and LLM judging
├── chunking/               Chunk-size and parent-context experiments
├── results/
│   ├── retrieval/<split>/   dense.json, sparse.json, hybrid.json, summary.json
│   ├── answers/<version>/   Generated answers, judgments, manual review
│   └── chunking/<split>/<run-id>/
│                           One folder per experiment run, with summary and per-query files
├── env.py                  Shared evaluation environment loader
└── metrics.py              Retrieval metrics
```

## Typical retrieval workflow

1. Put source files in `eval/corpus/`.
2. Generate recoverable question candidates:

   ```bash
   python -m eval.dataset.generate_candidates --count 60
   ```

3. Review `eval/data/candidates.jsonl`; remove weak or ambiguous candidates.
4. Build and validate the split, upload corpus files to the confirmed test
   tenant, and run dense, sparse, and hybrid retrieval:

   ```bash
   make eval-retrieval
   ```

   The command is implemented by `eval.retrieval.benchmark`; it creates
   `eval/data/dataset.jsonl` from saved candidates, validates it, uploads any
   unmapped corpus files, then stores results under
   `eval/results/retrieval/<split>/`.

The benchmark builder includes only answerable candidates and rewrites
`eval/data/dataset.jsonl` each time. Add hand-written unanswerable questions
after retrieval evaluation and before running `make eval`; do not rerun
`make eval-retrieval` unless you intend to rebuild the dataset.

The evaluation tenant and API settings come from the project-root `.env`.
`--confirm-test-tenant` is required for upload; verify the account and tenant
before running the benchmark.

## Answer and chunk experiments

- `make eval` generates and judges answer responses. Outputs are grouped under
  `eval/results/answers/<prompt-version>/`.
- `make eval-chunks` compares child sizes and parent-context settings. Every run
  gets a separate folder under `eval/results/chunking/dev/<run-id>/`.
- `make eval-chunks-test TEST_CHILD_SIZES=400,200` evaluates the baseline and a
  selected child size on test. Test outputs are grouped by split and run ID.
- If a test experiment stops after saving the baseline, continue with only the
  selected child size instead of evaluating test questions again:

  ```bash
  python -m eval.chunking.experiments \
    --split test --child-sizes 200 --parent-context off
  ```

The exact command-line options are available with `--help` on each module.

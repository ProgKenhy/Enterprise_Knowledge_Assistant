import os
from pathlib import Path

SUPPORTED_ENV_KEYS = {
    "EVAL_API_BASE_URL",
    "EVAL_USERNAME",
    "EVAL_PASSWORD",
    "EVAL_EXPECTED_TENANT_ID",
    "EVAL_LLM_BASE_URL",
    "EVAL_LLM_MODEL",
    "EVAL_LLM_API_KEY",
    "EVAL_LLM_JSON_MODE",
    "EVAL_ANSWER_BASE_URL",
    "EVAL_ANSWER_MODEL",
    "EVAL_ANSWER_API_KEY",
    "EVAL_ANSWER_MAX_TOKENS",
    "EVAL_JUDGE_BASE_URL",
    "EVAL_JUDGE_MODEL",
    "EVAL_JUDGE_API_KEY",
    "EVAL_QDRANT_URL",
}


def load_eval_env(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Create it with the evaluation settings listed in the README."
        )

    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if "=" not in stripped:
            raise ValueError(f"{path}:{line_number}: expected KEY=value")
        key, value = stripped.split("=", 1)
        key = key.strip()
        value = value.strip()
        if key not in SUPPORTED_ENV_KEYS and key.startswith("EVAL_"):
            raise ValueError(f"{path}:{line_number}: unsupported setting {key!r}")
        if key not in SUPPORTED_ENV_KEYS:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ.setdefault(key, value)

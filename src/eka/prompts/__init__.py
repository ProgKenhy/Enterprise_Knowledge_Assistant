"""Immutable prompt revisions, shared by the API and evaluation scripts."""

from pathlib import Path

VERSIONS = {
    "answer": "answer_v1",
    "router": "router_v1",
    "grade": "grade_v1",
    "rewrite": "rewrite_v1",
    "judge": "judge_v1",
    "candidate": "candidate_v1",
}


def prompt(name: str) -> str:
    path = Path(__file__).with_name(VERSIONS[name] + ".txt")
    return path.read_text(encoding="utf-8").removesuffix("\n")

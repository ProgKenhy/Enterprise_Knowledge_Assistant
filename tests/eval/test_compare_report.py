import pytest

from eval.compare_report import compare


def test_paired_report_distinguishes_partial_gains_and_full_answers():
    rows = [
        {
            "id": f"q{i}",
            "answerable": True,
            "rewrites": 1,
            "rag": {"seconds": 2, "correct": 0, "refused": True},
            "agent": {"seconds": 3, "correct": grade, "refused": False},
        }
        for i, grade in enumerate([2, 2, 2, 1])
    ]
    report = compare(rows)
    assert report["full_delta_pp"] == 75
    assert report["mcnemar_exact_p"] == pytest.approx(0.25)
    assert report["mean_change_pct"] == 50
    assert report["slower"] == 4
    assert report["rag"]["false_refusals"] == 4
    assert report["agent"]["partial"] == 1
    assert compare(rows[-1:])["mcnemar_exact_p"] == 1

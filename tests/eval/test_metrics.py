from eval.metrics import hit_at_k, reciprocal_rank


def test_reciprocal_rank_uses_first_relevant_result():
    assert reciprocal_rank([False, True, False]) == 0.5


def test_hit_at_k_counts_only_relevant_results_within_k():
    flags = [False, False, True]

    assert hit_at_k(flags, 2) == 0
    assert hit_at_k(flags, 3) == 1


def test_reciprocal_rank_is_zero_when_no_result_is_relevant():
    assert reciprocal_rank([False, False]) == 0.0

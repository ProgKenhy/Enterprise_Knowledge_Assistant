def hit_at_k(flags: list[bool], k: int) -> int:
    return int(any(flags[:k]))


def reciprocal_rank(flags: list[bool]) -> float:
    for rank, relevant in enumerate(flags, start=1):
        if relevant:
            return 1 / rank
    return 0.0

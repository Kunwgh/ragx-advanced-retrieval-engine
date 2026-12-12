import math


def _check_k(k: int) -> None:
    if k <= 0:
        raise ValueError("k must be positive")


def precision_at_k(grades, k):
    _check_k(k)
    return sum(1 for g in grades[:k] if g > 0) / k


def recall_at_k(grades, k, total_relevant):
    _check_k(k)
    if total_relevant == 0:
        return 0.0
    return sum(1 for g in grades[:k] if g > 0) / total_relevant


def reciprocal_rank(grades):
    for rank, g in enumerate(grades, start=1):
        if g > 0:
            return 1.0 / rank
    return 0.0


def _dcg(grades, k):
    return sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(grades[:k]))


def ndcg_at_k(grades, k, corpus_grades):
    """corpus_grades: grades of ALL chunks in the corpus, used for the ideal ranking."""
    _check_k(k)
    ideal = _dcg(sorted(corpus_grades, reverse=True), k)
    return _dcg(grades, k) / ideal if ideal > 0 else 0.0
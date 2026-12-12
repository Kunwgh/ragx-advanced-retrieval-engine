import math
import pytest
from src.evaluation.metrics import precision_at_k, recall_at_k, reciprocal_rank, ndcg_at_k
from src.evaluation.dataset import EvalQuery


def test_precision():
    assert precision_at_k([1, 0, 1], 2) == 0.5


def test_recall():
    assert recall_at_k([1, 0, 1], 3, total_relevant=2) == 1.0
    assert recall_at_k([1, 0, 1], 1, total_relevant=2) == 0.5
    assert recall_at_k([0, 0], 2, total_relevant=0) == 0.0


def test_reciprocal_rank():
    assert reciprocal_rank([0, 0, 1]) == pytest.approx(1 / 3)
    assert reciprocal_rank([0, 0]) == 0.0


def test_ndcg_perfect_and_degraded():
    assert ndcg_at_k([2, 0], 2, [2, 0, 0]) == pytest.approx(1.0)
    assert ndcg_at_k([0, 2], 2, [2, 0, 0]) == pytest.approx(1 / math.log2(3))


def test_invalid_k():
    with pytest.raises(ValueError):
        precision_at_k([1], 0)


def test_grade_for_ignores_whitespace_and_case():
    q = EvalQuery("q", "x", {"24 days of annual paid leave": 2})
    assert q.grade_for("Employee Leave Policy\n\nAll employees receive 24 DAYS of  annual paid leave.") == 2
    assert q.grade_for("Sick leave rules") == 0
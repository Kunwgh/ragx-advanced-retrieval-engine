import pytest
from src.evaluation.dataset import EvalQuery
from src.evaluation.evaluator import evaluate, format_report

CORPUS = [
    "All employees receive 24 days of annual paid leave.",
    "Unused days: carry forward up to 10 unused annual leave days.",
    "Sick leave requests must be submitted to the reporting manager.",
]

QUERY = EvalQuery("q1", "annual leave?", {"24 days of annual paid leave": 2})


def perfect(query, k):
    return [CORPUS[0], CORPUS[1], CORPUS[2]][:k]


def worst(query, k):
    return [CORPUS[2], CORPUS[1], CORPUS[0]][:k]


def test_perfect_beats_worst():
    res = evaluate([QUERY], CORPUS, {"perfect": perfect, "worst": worst}, ks=(1, 3))
    p, w = res["perfect"]["mean"], res["worst"]["mean"]
    assert p["mrr"] == 1.0
    assert p["recall@1"] == 1.0 and w["recall@1"] == 0.0
    assert p["ndcg@3"] == pytest.approx(1.0) and w["ndcg@3"] < 1.0
    assert w["mrr"] == pytest.approx(1 / 3)


def test_unmatched_label_raises():
    bad = EvalQuery("q2", "x", {"this text is nowhere": 2})
    with pytest.raises(ValueError):
        evaluate([bad], CORPUS, {"perfect": perfect}, ks=(1,))


def test_report_has_a_row_per_method():
    res = evaluate([QUERY], CORPUS, {"perfect": perfect, "worst": worst}, ks=(1, 3))
    report = format_report(res, ks=(1, 3))
    assert "| perfect |" in report and "| worst |" in report
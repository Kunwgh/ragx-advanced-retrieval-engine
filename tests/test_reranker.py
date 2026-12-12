
from types import SimpleNamespace

import pytest

from src.reranking.cross_encoder_reranker import CrossEncoderReranker


class FakeCrossEncoder:
    def predict(self, pairs):
        return [0.2, 0.9, 0.5]


def make_result(chunk_id, text):
    chunk = SimpleNamespace(
        chunk_id=chunk_id,
        text=text
    )

    return SimpleNamespace(
        chunk=chunk,
        score=0.03,
        dense_rank=1,
        sparse_rank=2
    )


def test_reranker_sorts_by_relevance_score():
    reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)
    reranker.model = FakeCrossEncoder()

    results = [
        make_result("a", "Employee leave policy"),
        make_result("b", "Annual paid leave is 24 days"),
        make_result("c", "Sick leave policy")
    ]

    reranked = reranker.rerank(
        query="How many annual paid leave days?",
        results=results,
        top_k=3
    )

    assert reranked[0]["chunk"].chunk_id == "b"
    assert reranked[1]["chunk"].chunk_id == "c"
    assert reranked[2]["chunk"].chunk_id == "a"


def test_reranker_returns_top_k_results():
    reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)
    reranker.model = FakeCrossEncoder()

    results = [
        make_result("a", "Policy A"),
        make_result("b", "Policy B"),
        make_result("c", "Policy C")
    ]

    reranked = reranker.rerank(
        query="policy",
        results=results,
        top_k=2
    )

    assert len(reranked) == 2


def test_reranker_rejects_empty_query():
    reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)
    reranker.model = FakeCrossEncoder()

    with pytest.raises(ValueError):
        reranker.rerank("", [])


def test_reranker_handles_empty_results():
    reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)
    reranker.model = FakeCrossEncoder()

    assert reranker.rerank("employee leave", []) == []

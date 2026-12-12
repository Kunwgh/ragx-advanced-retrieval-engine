
from types import SimpleNamespace
from src.retrieval.sparse_retriever import SparseSearchResult

import pytest

from src.ingestion.chunking import ChunkRecord
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.sparse_retriever import (
    SparseRetriever,
    SparseSearchResult
)


class FakeDenseRetriever:
    def __init__(self, results):
        self.results = results

    def search(self, query, limit=5, source=None):
        return self.results[:limit]

class FakeSparseRetriever:
    def __init__(self, results):
        self.results = results

    def search(self, query, top_k=5):
        return self.results[:top_k]


def make_chunk(chunk_id, text):
    return ChunkRecord(
        chunk_id=chunk_id,
        text=text,
        metadata={}
    )


def make_dense_result(chunk):
    return SimpleNamespace(
        id="qdrant-" + chunk.chunk_id,
        score=0.9,
        payload={
            "chunk_id": chunk.chunk_id,
            "text": chunk.text
        }
    )


def test_rrf_combines_dense_and_sparse_rankings():

    chunk_a = make_chunk("a", "Annual paid leave policy")
    chunk_b = make_chunk("b", "Vacation request policy")
    chunk_c = make_chunk("c", "Employee HR records")

    dense = FakeDenseRetriever([
        make_dense_result(chunk_a),
        make_dense_result(chunk_b)
    ])

    sparse = SparseRetriever([
        chunk_b,
        chunk_a,
        chunk_c
    ])

    hybrid = HybridRetriever(
        dense_retriever=dense,
        sparse_retriever=sparse
    )

    results = hybrid.search(
        query="employee vacation",
        top_k=3
    )

    assert len(results) == 3

    # Both A and B appear in both retrievers.
    # B has the better combined rank.
    assert results[0].chunk.chunk_id == "b"

    assert results[0].dense_rank == 2
    assert results[0].sparse_rank == 1


def test_rrf_merges_duplicate_chunks():
    chunk = make_chunk("a", "Annual paid leave")

    dense = FakeDenseRetriever([
        make_dense_result(chunk)
    ])

    sparse = FakeSparseRetriever([
        SparseSearchResult(chunk=chunk, score=2.0)
    ])

    hybrid = HybridRetriever(dense, sparse)
    results = hybrid.search("annual leave")

    assert len(results) == 1
    assert results[0].chunk.chunk_id == "a"
    assert results[0].dense_rank == 1
    assert results[0].sparse_rank == 1

def test_hybrid_retriever_rejects_empty_query():

    chunk = make_chunk("a", "Annual paid leave")

    hybrid = HybridRetriever(
        FakeDenseRetriever([make_dense_result(chunk)]),
        SparseRetriever([chunk])
    )

    with pytest.raises(ValueError):
        hybrid.search("")


def test_rrf_score_is_calculated_correctly():
    chunk = make_chunk("a", "Annual paid leave")

    hybrid = HybridRetriever(
        FakeDenseRetriever([make_dense_result(chunk)]),
        FakeSparseRetriever([
            SparseSearchResult(chunk=chunk, score=2.0)
        ]),
        rrf_k=60
    )

    results = hybrid.search("annual leave")

    expected_score = (1 / 61) + (1 / 61)

    assert results[0].score == pytest.approx(expected_score)
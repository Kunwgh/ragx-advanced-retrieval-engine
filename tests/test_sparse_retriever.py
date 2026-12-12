
from src.ingestion.chunking import ChunkRecord
from src.retrieval.sparse_retriever import SparseRetriever


def test_sparse_retriever_ranks_relevant_chunk_first():

    chunks = [
        ChunkRecord(
            chunk_id="1",
            text="Employees receive 24 days of annual paid leave.",
            metadata={}
        ),
        ChunkRecord(
            chunk_id="2",
            text="Vacation requests must be submitted 7 days before.",
            metadata={}
        ),
        ChunkRecord(
            chunk_id="3",
            text="HR maintains employee leave records.",
            metadata={}
        )
    ]

    retriever = SparseRetriever(chunks)

    results = retriever.search(
        query="vacation requests",
        top_k=3
    )

    assert len(results) > 0
    assert results[0].chunk.chunk_id == "2"
    assert results[0].score > 0


def test_sparse_retriever_rejects_empty_query():

    chunks = [
        ChunkRecord(
            chunk_id="1",
            text="Employee leave policy",
            metadata={}
        )
    ]

    retriever = SparseRetriever(chunks)

    try:
        retriever.search("")
        assert False, "Expected ValueError"
    except ValueError:
        pass

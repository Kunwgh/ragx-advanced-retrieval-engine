
from dataclasses import dataclass

from src.ingestion.chunking import ChunkRecord
from src.retrieval.sparse_retriever import SparseRetriever


@dataclass
class HybridSearchResult:
    chunk: ChunkRecord
    score: float
    dense_rank: int | None
    sparse_rank: int | None


class HybridRetriever:

    def __init__(
        self,
        dense_retriever,
        sparse_retriever: SparseRetriever,
        rrf_k: int = 60
    ):
        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive")

        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever
        self.rrf_k = rrf_k

    @staticmethod
    def _convert_dense_result(result) -> ChunkRecord:
        """Convert a Qdrant result into a ChunkRecord."""

        payload = result.payload or {}

        metadata = {
            key: value
            for key, value in payload.items()
            if key not in ("text", "chunk_id")
        }

        chunk_id = payload.get("chunk_id")

        if not chunk_id:
            raise ValueError(
                "Qdrant payload is missing the original chunk_id. "
                "Re-index the documents."
            )

        return ChunkRecord(
            chunk_id=chunk_id,
            text=payload.get("text", ""),
            metadata=metadata
        )

    def search(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 20,
        source: str | None = None
    ) -> list[HybridSearchResult]:

        if not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k <= 0 or candidate_k <= 0:
            raise ValueError("top_k and candidate_k must be positive")

        # Dense retrieval
        dense_results = self.dense_retriever.search(
            query=query,
            limit=candidate_k,
            source=source
        )

        # Sparse retrieval
        sparse_results = self.sparse_retriever.search(
            query=query,
            top_k=candidate_k
        )

        fused_results = {}

        # Fuse dense rankings
        for rank, result in enumerate(dense_results, start=1):

            chunk = self._convert_dense_result(result)
            chunk_id = chunk.chunk_id

            fused_results.setdefault(
                chunk_id,
                {
                    "chunk": chunk,
                    "score": 0.0,
                    "dense_rank": None,
                    "sparse_rank": None
                }
            )

            fused_results[chunk_id]["score"] += (
                1 / (self.rrf_k + rank)
            )

            fused_results[chunk_id]["dense_rank"] = rank

        # Fuse sparse rankings
        for rank, result in enumerate(sparse_results, start=1):

            chunk = result.chunk
            chunk_id = chunk.chunk_id

            fused_results.setdefault(
                chunk_id,
                {
                    "chunk": chunk,
                    "score": 0.0,
                    "dense_rank": None,
                    "sparse_rank": None
                }
            )

            fused_results[chunk_id]["score"] += (
                1 / (self.rrf_k + rank)
            )

            fused_results[chunk_id]["sparse_rank"] = rank

        # Sort by fused RRF score
        ranked_results = sorted(
            fused_results.values(),
            key=lambda item: item["score"],
            reverse=True
        )

        return [
            HybridSearchResult(**item)
            for item in ranked_results[:top_k]
        ]

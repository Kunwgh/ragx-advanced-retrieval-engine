
import re
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from src.ingestion.chunking import ChunkRecord


@dataclass
class SparseSearchResult:
    chunk: ChunkRecord
    score: float


class SparseRetriever:

    def __init__(self, chunks: list[ChunkRecord]):
        if not chunks:
            raise ValueError("Cannot build BM25 index with no chunks")

        self.chunks = chunks

        # Tokenize all documents
        self.tokenized_corpus = [
            self._tokenize(chunk.text)
            for chunk in chunks
        ]

        # Build BM25 index
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Convert text into lowercase word tokens."""
        return re.findall(r"\b\w+\b", text.lower())

    def search(
        self,
        query: str,
        top_k: int = 5
    ) -> list[SparseSearchResult]:

        if not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        query_tokens = self._tokenize(query)

        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True
        )

        results = []

        for index in ranked_indices[:top_k]:

            score = float(scores[index])

            if score <= 0:
                continue

            results.append(
                SparseSearchResult(
                    chunk=self.chunks[index],
                    score=score
                )
            )

        return results

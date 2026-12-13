from dataclasses import dataclass, field


@dataclass
class SourceInfo:
    index: int
    source: str
    text: str
    rerank_score: float | None
    dense_rank: int | None
    sparse_rank: int | None


@dataclass
class RAGResponse:
    question: str
    answer: str
    answered: bool
    sources: list[SourceInfo] = field(default_factory=list)
    top_scores: list[float] = field(default_factory=list)
    search_query: str = ""
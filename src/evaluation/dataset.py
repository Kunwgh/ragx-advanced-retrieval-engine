import json
import re
from dataclasses import dataclass
from pathlib import Path


def normalize(text: str) -> str:
    """Lowercase and collapse whitespace so matching ignores formatting."""
    return re.sub(r"\s+", " ", text).strip().lower()


@dataclass(frozen=True)
class EvalQuery:
    query_id: str
    query: str
    relevant: dict  # snippet -> grade (1 = related, 2 = answers the question)

    def grade_for(self, chunk_text: str) -> int:
        """Highest grade of any labelled snippet contained in the chunk."""
        text = normalize(chunk_text)
        return max(
            (g for snippet, g in self.relevant.items() if normalize(snippet) in text),
            default=0,
        )


def load_dataset(path) -> list:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    queries, seen = [], set()
    for item in raw:
        qid = item["query_id"]
        if qid in seen:
            raise ValueError(f"Duplicate query_id: {qid}")
        seen.add(qid)
        relevant = item["relevant"]
        if not relevant:
            raise ValueError(f"{qid}: needs at least one relevant snippet")
        if any(g not in (1, 2) for g in relevant.values()):
            raise ValueError(f"{qid}: grades must be 1 or 2")
        queries.append(EvalQuery(qid, item["query"], relevant))
    return queries
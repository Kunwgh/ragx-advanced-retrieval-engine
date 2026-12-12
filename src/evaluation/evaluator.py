from statistics import mean

from src.evaluation.metrics import (
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def evaluate(queries, corpus_texts, retrievers, ks=(1, 3, 5)):
    """
    queries:      list[EvalQuery]
    corpus_texts: text of every chunk in the index (for total relevant / ideal DCG)
    retrievers:   {name: fn(query: str, k: int) -> list[str]} chunk texts in ranked order
    """
    depth = max(ks)
    results = {}

    for name, retrieve in retrievers.items():
        per_query = []
        for q in queries:
            corpus_grades = [q.grade_for(t) for t in corpus_texts]
            total_relevant = sum(1 for g in corpus_grades if g > 0)
            if total_relevant == 0:
                raise ValueError(
                    f"{q.query_id}: no corpus chunk matches any labelled snippet "
                    "(typo in the dataset, or chunking changed?)"
                )

            grades = [q.grade_for(t) for t in retrieve(q.query, depth)]

            row = {"query_id": q.query_id, "mrr": reciprocal_rank(grades)}
            for k in ks:
                row[f"precision@{k}"] = precision_at_k(grades, k)
                row[f"recall@{k}"] = recall_at_k(grades, k, total_relevant)
                row[f"ndcg@{k}"] = ndcg_at_k(grades, k, corpus_grades)
            per_query.append(row)

        metric_names = [m for m in per_query[0] if m != "query_id"]
        results[name] = {
            "mean": {m: mean(r[m] for r in per_query) for m in metric_names},
            "per_query": per_query,
        }
    return results


def format_report(results, ks=(1, 3, 5)):
    """Markdown comparison table of mean metrics per retrieval method."""
    metrics = ["mrr"] + [f"{m}@{k}" for k in ks for m in ("recall", "precision", "ndcg")]
    lines = [
        "| Method | " + " | ".join(metrics) + " |",
        "|---" * (len(metrics) + 1) + "|",
    ]
    for name, res in results.items():
        cells = " | ".join(f"{res['mean'][m]:.3f}" for m in metrics)
        lines.append(f"| {name} | {cells} |")
    return "\n".join(lines)
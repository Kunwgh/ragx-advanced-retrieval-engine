import argparse
from pathlib import Path

from src.ingestion.document_loader import DocumentLoader
from src.ingestion.chunking import DocumentChunker
from src.embeddings.embedding_model import EmbeddingEngine
from src.vectorstore.qdrant_store import QdrantStore
from src.ingestion.corpus import load_corpus_chunks

from src.retrieval.dense_retriever import DenseRetriever
from src.retrieval.sparse_retriever import SparseRetriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.reranking.cross_encoder_reranker import CrossEncoderReranker

from src.evaluation.dataset import load_dataset
from src.evaluation.evaluator import evaluate, format_report

DOCUMENT_DIR = Path("data/documents")
DATASET_PATH = Path("data/evaluation/retrieval_dataset.json")
REPORT_PATH = Path("data/evaluation/report.md")
EXTENSIONS = {".txt", ".pdf", ".docx"}



def per_query_table(results, metric="mrr"):
    methods = list(results)
    ids = [row["query_id"] for row in results[methods[0]]["per_query"]]
    lines = [
        f"| Query | " + " | ".join(methods) + " |",
        "|---" * (len(methods) + 1) + "|",
    ]
    for i, qid in enumerate(ids):
        cells = " | ".join(
            f"{results[m]['per_query'][i][metric]:.3f}" for m in methods
        )
        lines.append(f"| {qid} | {cells} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-k", type=int, default=20,
                        help="candidates per retriever fed into RRF")
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 3, 5])
    args = parser.parse_args()
    ks = tuple(args.ks)
    depth = max(ks)

    chunks = load_corpus_chunks()
    corpus_texts = [c.text for c in chunks]
    corpus_ids = {c.chunk_id for c in chunks}
    queries = load_dataset(DATASET_PATH)
    print(f"Documents dir: {DOCUMENT_DIR} | chunks: {len(chunks)} | queries: {len(queries)}")

    engine = EmbeddingEngine()
    store = QdrantStore(collection_name="ragx_documents", vector_size=engine.dimension)

    try:
        dense = DenseRetriever(engine=engine, store=store)
        sparse = SparseRetriever(chunks)
        hybrid = HybridRetriever(dense_retriever=dense, sparse_retriever=sparse)
        reranker = CrossEncoderReranker()

        indexed = dense.search(query="index check", limit=len(chunks) + 100, source=None)
        indexed_ids = {(h.payload or {}).get("chunk_id") for h in indexed}
        if indexed_ids != corpus_ids:
            raise SystemExit(
                f"Qdrant holds {len(indexed_ids)} chunks but the documents produce "
                f"{len(corpus_ids)} ({len(corpus_ids - indexed_ids)} missing, "
                f"{len(indexed_ids - corpus_ids)} stale). Re-run scripts/index_documents.py."
            )
        

        def dense_fn(query, k):
            hits = dense.search(query=query, limit=k, source=None)
            texts = []
            for hit in hits:
                cid = (hit.payload or {}).get("chunk_id")
                if cid not in corpus_ids:
                    raise SystemExit(
                        "Qdrant index does not match the current documents/chunking. "
                        "Re-run scripts/index_documents.py and try again."
                    )
                texts.append(hit.payload["text"])
            return texts

        def sparse_fn(query, k):
            return [r.chunk.text for r in sparse.search(query=query, top_k=k)]

        def hybrid_fn(query, k):
            results = hybrid.search(query=query, top_k=k,
                                    candidate_k=args.candidate_k, source=None)
            return [r.chunk.text for r in results]

        def hybrid_rerank_fn(query, k):
            candidates = hybrid.search(query=query, top_k=args.candidate_k,
                                       candidate_k=args.candidate_k, source=None)
            reranked = reranker.rerank(query=query, results=candidates, top_k=k)
            return [r["chunk"].text for r in reranked]

        retrievers = {
            "dense": dense_fn,
            "sparse (BM25)": sparse_fn,
            "hybrid (RRF)": hybrid_fn,
            "hybrid + rerank": hybrid_rerank_fn,
        }

        results = evaluate(queries, corpus_texts, retrievers, ks=ks)
    finally:
        store.close()

    report = "\n".join([
        "# Retrieval evaluation",
        "",
        f"Chunks: {len(chunks)} | Queries: {len(queries)} | candidate_k: {args.candidate_k}",
        "",
        "## Mean metrics",
        "",
        format_report(results, ks=ks),
        "",
        "## Per-query reciprocal rank",
        "",
        per_query_table(results, "mrr"),
        "",
    ])
    REPORT_PATH.write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"Saved to {REPORT_PATH}")


if __name__ == "__main__":
    main()
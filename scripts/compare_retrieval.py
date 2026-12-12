
from src.ingestion.document_loader import DocumentLoader
from src.ingestion.chunking import DocumentChunker
from src.embeddings.embedding_model import EmbeddingEngine
from src.vectorstore.qdrant_store import QdrantStore

from src.retrieval.dense_retriever import DenseRetriever
from src.retrieval.sparse_retriever import SparseRetriever
from src.retrieval.hybrid_retriever import HybridRetriever

from src.reranking.cross_encoder_reranker import CrossEncoderReranker


def print_separator(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


def main():

    # 1. Load documents
    loader = DocumentLoader()

    documents = loader.load(
        "data/documents/employee_policy.txt"
    )

    print(f"\nLoaded documents: {len(documents)}")

    # 2. Generate chunks using the same indexing configuration
    chunker = DocumentChunker(
        chunk_size=150,
        chunk_overlap=30
    )

    chunks = chunker.split(documents)

    print(f"Generated chunks: {len(chunks)}")

    # 3. Initialize embedding engine
    engine = EmbeddingEngine()

    # 4. Initialize Qdrant
    store = QdrantStore(
        collection_name="ragx_documents",
        vector_size=engine.dimension
    )

    try:

        # 5. Initialize retrievers
        dense_retriever = DenseRetriever(
            engine=engine,
            store=store
        )

        sparse_retriever = SparseRetriever(chunks)

        hybrid_retriever = HybridRetriever(
            dense_retriever=dense_retriever,
            sparse_retriever=sparse_retriever
        )

        # 6. Initialize Cross-Encoder reranker
        reranker = CrossEncoderReranker()

        # 7. Define query
        query = "How many annual paid leave days are available?"

        print_separator("RETRIEVAL QUERY")
        print(query)

        # 8. Dense retrieval
        dense_results = dense_retriever.search(
            query=query,
            limit=3,
            source="employee_policy.txt"
        )

        # 9. Sparse retrieval
        sparse_results = sparse_retriever.search(
            query=query,
            top_k=3
        )

        # 10. Hybrid retrieval
        hybrid_results = hybrid_retriever.search(
            query=query,
            top_k=3,
            candidate_k=5,
            source="employee_policy.txt"
        )

        # 11. Cross-Encoder reranking
        reranked_results = reranker.rerank(
            query=query,
            results=hybrid_results,
            top_k=3
        )

        # 12. Display dense results
        print_separator("DENSE RETRIEVAL")

        for rank, result in enumerate(dense_results, start=1):
            print(f"\nRank: {rank}")
            print(f"Similarity Score: {result.score:.4f}")
            print(f"Text: {result.payload.get('text', '')}")

        # 13. Display sparse results
        print_separator("SPARSE RETRIEVAL (BM25)")

        for rank, result in enumerate(sparse_results, start=1):
            print(f"\nRank: {rank}")
            print(f"BM25 Score: {result.score:.4f}")
            print(f"Text: {result.chunk.text}")

        # 14. Display hybrid results
        print_separator("HYBRID RETRIEVAL (RRF)")

        for rank, result in enumerate(hybrid_results, start=1):
            print(f"\nRank: {rank}")
            print(f"RRF Score: {result.score:.6f}")
            print(f"Dense Rank: {result.dense_rank}")
            print(f"Sparse Rank: {result.sparse_rank}")
            print(f"Text: {result.chunk.text}")

        # 15. Display reranked results
        print_separator("HYBRID + CROSS-ENCODER RERANKING")

        for rank, result in enumerate(reranked_results, start=1):
            print(f"\nRank: {rank}")
            print(f"Reranker Score: {result['score']:.4f}")
            print(f"Original Dense Rank: {result['dense_rank']}")
            print(f"Original Sparse Rank: {result['sparse_rank']}")
            print(f"Text: {result['chunk'].text}")

        print_separator("COMPARISON COMPLETED")

    finally:
        store.close()


if __name__ == "__main__":
    main()

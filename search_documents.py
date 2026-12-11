from src.embeddings.embedding_model import EmbeddingEngine
from src.vectorstore.qdrant_store import QdrantStore


def main():

    # Initialize embedding engine
    engine = EmbeddingEngine()

    # Initialize Qdrant
    store = QdrantStore(
        collection_name="ragx_documents",
        vector_size=engine.dimension
    )

    try:

        while True:

            query = input("\nAsk a question (or type exit): ")

            if query.lower().strip() == "exit":
                break

            if not query.strip():
                continue

            # Convert user query into an embedding
            query_embedding = engine.embed_text(query)

            # Retrieve relevant chunks
            results = store.search(
                query_embedding=query_embedding,
                limit=5,
                source="employee_policy.txt"
            )

            print("\nRETRIEVED RESULTS")
            print("=================")

            if not results:
                print("No matching documents found.")
                continue

            for index, result in enumerate(results, start=1):

                payload = result.payload or {}

                print(f"\nResult {index}")
                print(f"Score: {result.score:.4f}")
                print(f"Source: {payload.get('source')}")
                print(f"Page: {payload.get('page')}")
                print(f"Chunk: {payload.get('chunk_index')}")
                print(f"Content: {payload.get('text')}")

                print("-" * 60)

    finally:
        store.close()


if __name__ == "__main__":
    main()

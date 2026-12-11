
from src.ingestion.document_loader import DocumentLoader
from src.ingestion.chunking import DocumentChunker
from src.embeddings.embedding_model import EmbeddingEngine
from src.vectorstore.qdrant_store import QdrantStore


def main():

    # 1. Load documents
    loader = DocumentLoader()

    documents = loader.load(
        "data/documents/employee_policy.txt"
    )

    print(f"\nLoaded documents: {len(documents)}")

    # 2. Generate chunks
    chunker = DocumentChunker(
        chunk_size=150,
        chunk_overlap=30
    )

    chunks = chunker.split(documents)

    print(f"Generated chunks: {len(chunks)}")

    # 3. Generate embeddings
    engine = EmbeddingEngine()

    chunk_texts = [
        chunk.text for chunk in chunks
    ]

    embeddings = engine.embed_documents(chunk_texts)

    print(f"Embedding shape: {embeddings.shape}")

    # 4. Initialize Qdrant
    store = QdrantStore(
        collection_name="ragx_documents",
        vector_size=engine.dimension
    )

    try:
        # 5. Store chunks and vectors
        store.add_chunks(
            chunks=chunks,
            embeddings=embeddings
        )

    finally:
        store.close()


if __name__ == "__main__":
    main()

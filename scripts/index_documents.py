from src.ingestion.corpus import load_corpus_chunks
from src.embeddings.embedding_model import EmbeddingEngine
from src.vectorstore.qdrant_store import QdrantStore


def main():
    chunks = load_corpus_chunks()
    print(f"Generated chunks: {len(chunks)}")

    engine = EmbeddingEngine()
    embeddings = engine.embed_documents([chunk.text for chunk in chunks])
    print(f"Embedding shape: {embeddings.shape}")

    store = QdrantStore(
        collection_name="ragx_documents",
        vector_size=engine.dimension
    )

    try:
        store.add_chunks(chunks=chunks, embeddings=embeddings)
    finally:
        store.close()


if __name__ == "__main__":
    main()
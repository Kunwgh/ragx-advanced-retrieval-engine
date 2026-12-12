
from src.embeddings.embedding_model import EmbeddingEngine
from src.vectorstore.qdrant_store import QdrantStore


class DenseRetriever:

    def __init__(
        self,
        engine: EmbeddingEngine,
        store: QdrantStore
    ):
        self.engine = engine
        self.store = store

    def search(
        self,
        query: str,
        limit: int = 5,
        source: str | None = None
    ):
        query_embedding = self.engine.embed_text(query)

        return self.store.search(
            query_embedding=query_embedding,
            limit=limit,
            source=source
        )

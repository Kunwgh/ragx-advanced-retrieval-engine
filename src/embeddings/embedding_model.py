import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingEngine:

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    ):

        print(f"Loading embedding model: {model_name}")

        self.model = SentenceTransformer(model_name)

        for p in self.model.parameters():
            p.data = p.data.clone()
        for b in self.model.buffers():
            b.data = b.data.clone()
        self.model.eval()

        self.dimension = self.model.get_sentence_embedding_dimension()

        print(f"Embedding dimension: {self.dimension}")

    def embed_text(self, text: str) -> np.ndarray:

        if not text or not text.strip():
            raise ValueError("Input text cannot be empty")

        embedding = self.model.encode(
            text,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        return embedding.astype(np.float32)

    def embed_documents(
        self,
        documents: list[str],
        batch_size: int = 32
    ) -> np.ndarray:

        if not documents:
            return np.empty((0, self.dimension), dtype=np.float32)

        if any(not text or not text.strip() for text in documents):
            raise ValueError("Documents cannot contain empty text")

        embeddings = self.model.encode(
            documents,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        return embeddings.astype(np.float32)

    def similarity(
        self,
        embedding_a: np.ndarray,
        embedding_b: np.ndarray
    ) -> float:

        return float(np.dot(embedding_a, embedding_b))

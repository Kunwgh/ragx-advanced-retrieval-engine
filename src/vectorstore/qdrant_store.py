
import uuid
from pathlib import Path

from qdrant_client import QdrantClient, models


class QdrantStore:

    def __init__(
        self,
        collection_name: str = "ragx_documents",
        storage_path: str = "./storage/qdrant",
        vector_size: int = 384
    ):

        self.collection_name = collection_name
        self.vector_size = vector_size

        Path(storage_path).mkdir(
            parents=True,
            exist_ok=True
        )

        self.client = QdrantClient(
            path=storage_path
        )

        self._create_collection()

    def _create_collection(self):

        if not self.client.collection_exists(
            collection_name=self.collection_name
        ):

            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=self.vector_size,
                    distance=models.Distance.COSINE
                )
            )

            print(
                f"Created collection: {self.collection_name}"
            )

        else:

            info = self.client.get_collection(
                collection_name=self.collection_name
            )

            if info.config.params.vectors.size != self.vector_size:
                raise ValueError(
                    "Existing collection has an incompatible vector size"
                )

            print(
                f"Using existing collection: {self.collection_name}"
            )

    @staticmethod
    def _point_id(chunk_id: str) -> str:
        # Convert our SHA-256 chunk ID into a deterministic UUID.
        return str(uuid.UUID(hex=chunk_id[:32]))

    def add_chunks(self, chunks, embeddings):

        if len(chunks) != len(embeddings):
            raise ValueError(
                "Number of chunks and embeddings must match"
            )

        points = []

        for chunk, embedding in zip(chunks, embeddings):

            payload = {
                "text": chunk.text,
                "chunk_id": chunk.chunk_id,
                **chunk.metadata
            }

            points.append(
                models.PointStruct(
                    id=self._point_id(chunk.chunk_id),
                    vector=embedding.tolist(),
                    payload=payload
                )
            )

        if points:
            self.client.upsert(
                collection_name=self.collection_name,
                points=points,
                wait=True
            )

        print(f"Stored {len(points)} chunks in Qdrant")

    def search(
        self,
        query_embedding,
        limit: int = 5,
        source: str | None = None
    ):

        query_filter = None

        if source:
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="source",
                        match=models.MatchValue(value=source)
                    )
                ]
            )

        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_embedding.tolist(),
            query_filter=query_filter,
            limit=limit,
            with_payload=True
        )

        return results.points

    def close(self):
        self.client.close()

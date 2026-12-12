
from sentence_transformers import CrossEncoder


class CrossEncoderReranker:

    def __init__(
        self,
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"
    ):
        print(f"Loading reranker: {model_name}")

        self.model = CrossEncoder(
            model_name,
            device="cpu"
        )

        # Copy weights out of memory-mapped safetensors into regular memory
        # (fixes the bus error / NaN scores on this machine)
        for p in self.model.model.parameters():
            p.data = p.data.clone()
        for b in self.model.model.buffers():
            b.data = b.data.clone()

        self.model.model.eval()  

    def rerank(self, query, results, top_k=5):

        if not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if not results:
            return []

        pairs = [
            (query, result.chunk.text)
            for result in results
        ]

        scores = self.model.predict(pairs)

        reranked = []

        for result, score in zip(results, scores):
            reranked.append({
                "chunk": result.chunk,
                "score": float(score),
                "dense_rank": result.dense_rank,
                "sparse_rank": result.sparse_rank
            })

        reranked.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        return reranked[:top_k]

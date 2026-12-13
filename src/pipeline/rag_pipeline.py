from src.pipeline.schemas import RAGResponse, SourceInfo
from src.generation.prompt_templates import NO_ANSWER


class RAGPipeline:
    def __init__(
        self,
        hybrid,
        reranker,
        generator,
        candidate_k=10,
        top_k=3,
        min_rerank_score=-9.5,
        store=None,
        rewriter=None,
        rewrite_queries=False,
    ):
        self.hybrid = hybrid
        self.reranker = reranker
        self.generator = generator
        self.candidate_k = candidate_k
        self.top_k = top_k
        self.min_rerank_score = min_rerank_score
        self.store = store
        self.rewriter = rewriter
        self.rewrite_queries = rewrite_queries

    def query(self, question: str, history=None) -> RAGResponse:
        search_query = question
        if self.rewrite_queries and self.rewriter is not None:
            search_query = self.rewriter.rewrite(question, history)

        candidates = self.hybrid.search(
            query=search_query, top_k=self.candidate_k, candidate_k=self.candidate_k
        )
        reranked = self.reranker.rerank(
            query=search_query, results=candidates, top_k=self.top_k
        )
        top_scores = [float(r["score"]) for r in reranked]

        kept = [r for r in reranked if r["score"] >= self.min_rerank_score]
        if not kept:
            return RAGResponse(
                question=question, answer=NO_ANSWER, answered=False,
                top_scores=top_scores, search_query=search_query,
            )

        answer = self.generator.generate(search_query, [r["chunk"] for r in kept])
        sources = [
            SourceInfo(
                index=i,
                source=r["chunk"].metadata.get("source", "unknown"),
                text=r["chunk"].text.strip(),
                rerank_score=float(r["score"]),
                dense_rank=r["dense_rank"],
                sparse_rank=r["sparse_rank"],
            )
            for i, r in enumerate(kept, start=1)
        ]
        return RAGResponse(
            question=question,
            answer=answer,
            answered=answer.strip() != NO_ANSWER,
            sources=sources,
            top_scores=top_scores,
            search_query=search_query,
        )

    def close(self):
        if self.store is not None:
            self.store.close()

    @classmethod
    def from_default(cls, llm_model="llama3.2:3b", **kwargs):
        from src.ingestion.corpus import load_corpus_chunks
        from src.embeddings.embedding_model import EmbeddingEngine
        from src.vectorstore.qdrant_store import QdrantStore
        from src.retrieval.dense_retriever import DenseRetriever
        from src.retrieval.sparse_retriever import SparseRetriever
        from src.retrieval.hybrid_retriever import HybridRetriever
        from src.reranking.cross_encoder_reranker import CrossEncoderReranker
        from src.generation.llm_client import OllamaClient
        from src.generation.answer_generator import AnswerGenerator
        from src.generation.query_rewriter import QueryRewriter

        chunks = load_corpus_chunks()
        engine = EmbeddingEngine()
        store = QdrantStore(
            collection_name="ragx_documents", vector_size=engine.dimension
        )
        hybrid = HybridRetriever(
            dense_retriever=DenseRetriever(engine=engine, store=store),
            sparse_retriever=SparseRetriever(chunks),
        )
        llm = OllamaClient(model=llm_model)
        return cls(
            hybrid=hybrid,
            reranker=CrossEncoderReranker(),
            generator=AnswerGenerator(llm),
            rewriter=QueryRewriter(llm),
            store=store,
            **kwargs,
        )
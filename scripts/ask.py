import argparse

from src.pipeline.rag_pipeline import RAGPipeline


def show(response):
    print(f"\nANSWER\n{response.answer}\n")
    if response.sources:
        print("SOURCES")
        for s in response.sources:
            print(f"[{s.index}] {s.source} (rerank score {s.rerank_score:.2f})")
            print(f"    {s.text[:120]}")
    print("Top rerank scores:", [round(s, 2) for s in response.top_scores])
    print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="?")
    parser.add_argument("--model", default="llama3.2:3b")
    parser.add_argument("--min-score", type=float, default=-9.5)
    args = parser.parse_args()

    pipeline = RAGPipeline.from_default(
        llm_model=args.model, min_rerank_score=args.min_score
    )
    try:
        if args.question:
            show(pipeline.query(args.question))
        else:
            print("Ask a question (empty line to quit).")
            while True:
                q = input("> ").strip()
                if not q:
                    break
                show(pipeline.query(q))
    finally:
        pipeline.close()


if __name__ == "__main__":
    main()
<div align="center">

# 🔎 RAGX

### Advanced Retrieval Engine: hybrid search, reranking and grounded answers, fully local

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-Vector_DB-DC244C?style=for-the-badge)
![Ollama](https://img.shields.io/badge/Ollama-Local_LLM-000000?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Cost](https://img.shields.io/badge/Paid_APIs-0-22C55E?style=for-the-badge)

**Dense + BM25 → RRF → Cross-encoder → Cited answer, or an honest "I don't know".**

</div>

---

## 📸 See it in action

<table>
<tr>
<td width="50%" align="center"><b>✅ Grounded answer with sources</b><br><br><img src="docs/screenshot-refusal.png" alt="RAGX answering with cited sources"></td>
<td width="50%" align="center"><b>🛑 Refuses when the documents don't say</b><br><br><img src="docs/screenshot-answer.png" alt="RAGX refusing an unanswerable question"></td>
</tr>
</table>

---

## ✨ Why RAGX is different

Most RAG demos stop at "embed and search". RAGX measures what each stage contributes:

| | |
|---|---|
| 🧲 **Hybrid retrieval** | Dense embeddings (MiniLM + Qdrant) *and* BM25, fused with Reciprocal Rank Fusion |
| 🎯 **Cross-encoder reranking** | Rescores the candidates with `ms-marco-MiniLM-L-6-v2` |
| 📎 **Citations** | Every answer points to numbered source passages with their scores |
| 🛡️ **Honest refusals** | A relevance threshold plus a strict prompt: no passage, no guess |
| 🧠 **Query rewriting** | Optional: resolves follow-ups like "what is he doing now?" using chat history |
| 📊 **Built-in benchmark** | Recall@K, Precision@K, MRR and nDCG@K across all four retrieval modes |
| 💸 **100% local** | Embedded Qdrant, local models, Ollama. No API keys, no cost |

---

## 🧭 Architecture

```mermaid
flowchart TD
    A[📄 PDF · DOCX · TXT] --> B[✂️ Chunking]
    B --> C[🧮 Embeddings<br/>MiniLM-L6-v2]
    C --> D[(🗄️ Qdrant<br/>dense index)]
    B --> E[(📚 BM25<br/>sparse index)]
    Q[❓ Question] --> R[🧠 Optional query rewrite]
    R --> D
    R --> E
    D --> F[🔀 Reciprocal Rank Fusion]
    E --> F
    F --> G[🎯 Cross-encoder reranker]
    G --> H{Relevant enough?}
    H -- yes --> I[🤖 Ollama LLM<br/>grounded answer + citations]
    H -- no --> J[🛑 I don't have enough information]

    style A fill:#3776AB,color:#fff,stroke:none
    style D fill:#DC244C,color:#fff,stroke:none
    style E fill:#F59E0B,color:#fff,stroke:none
    style F fill:#7C5CFF,color:#fff,stroke:none
    style G fill:#00A8E8,color:#fff,stroke:none
    style I fill:#22C55E,color:#fff,stroke:none
    style J fill:#EF4444,color:#fff,stroke:none
```

---

## 📊 Benchmark

16 questions over a 4-document corpus (19 chunks). Labels are text snippets, not chunk IDs, so the dataset stays valid when you change the chunk size. Reproduce it with `scripts/evaluate_retrieval.py`.

**Mean reciprocal rank (higher is better):**

```
Dense            ███████████████████░  0.969
BM25             ████████████████░░░░  0.797
Hybrid (RRF)     ██████████████████░░  0.875
Hybrid + rerank  ████████████████████  1.000
```

| Method | MRR | Recall@1 | nDCG@3 |
|---|---|---|---|
| 🔵 Dense | 0.969 | 0.906 | 0.977 |
| 🟠 BM25 | 0.797 | 0.719 | 0.787 |
| 🟣 Hybrid (RRF) | 0.875 | 0.781 | 0.891 |
| 🟢 Hybrid + cross-encoder | **1.000** | **0.969** | **1.000** |

<details>
<summary><b>🔍 What the numbers actually show (click to expand)</b></summary>

- **BM25 fails on paraphrases** that share no words with the answer ("drinks" vs "alcohol"). Dense retrieval handles them.
- **Plain RRF scored below dense alone.** Noisy BM25 matches pulled correct chunks down. Weighted fusion and stopword-aware BM25 are the next things to try.
- **The reranker is perfect on this set**, but the corpus is small, so the candidate pool covers almost every chunk. This measures reranking accuracy, not recovery from a weak first stage.
- **16 queries is a small sample**, and I wrote the questions from the documents, so they are easier than real user questions. Treat differences of one or two queries as noise.

</details>

---

## 🚀 Quick start

Requires Python 3.12 and [Ollama](https://ollama.com).

```bash
# 1. Environment
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock.txt

# 2. Local LLM (keep `ollama serve` running in another terminal)
ollama pull llama3.2:3b
ollama serve

# 3. Index the sample documents and ask something
PYTHONPATH=. python scripts/index_documents.py
PYTHONPATH=. python scripts/ask.py "How many annual paid leave days are available?"

# 4. Or use the chat UI
PYTHONPATH=. streamlit run frontend/app.py
```

<details>
<summary><b>🧪 Evaluate and test</b></summary>

```bash
PYTHONPATH=. python scripts/evaluate_retrieval.py --candidate-k 20
PYTHONPATH=. pytest tests -q
```

</details>

<details>
<summary><b>⚙️ Configuration</b></summary>

| Setting | Where | Default |
|---|---|---|
| Chunk size / overlap | env `RAGX_CHUNK_SIZE`, `RAGX_CHUNK_OVERLAP` | 150 / 30 |
| Candidates fed to the reranker | UI slider, `candidate_k` | 10 |
| Passages sent to the LLM | UI slider, `top_k` | 3 |
| Relevance threshold (rerank score) | UI slider, `min_rerank_score` | -9.5 |
| LLM | `--model` in `ask.py` | `llama3.2:3b` |

Short policy sentences work well at 150 characters. For resumes and reports, 500 / 80 keeps headings with their content. Use the same values when indexing and when running the app.

</details>

> ⚠️ Embedded Qdrant allows **one process at a time**. Stop the Streamlit app before running the scripts, and the reverse.

---

## 🗂️ Project layout

```
src/
├── ingestion/     document loading, chunking, corpus loader
├── embeddings/    sentence-transformers wrapper
├── vectorstore/   Qdrant store
├── retrieval/     dense · sparse (BM25) · hybrid (RRF)
├── reranking/     cross-encoder reranker
├── generation/    Ollama client · prompts · context builder · answer generator · query rewriter
├── pipeline/      RAGPipeline orchestration and response schemas
└── evaluation/    dataset loader · metrics · evaluator
scripts/           index · ask · compare · evaluate
frontend/          Streamlit app
tests/             unit tests
data/              sample documents, evaluation dataset and reports
```

---

## 🧗 Known limitations

- A **3B local model** sometimes mis-phrases answers or fails to rewrite follow-up questions. A larger Ollama model (for example `llama3.1:8b`) improves this.
- The **relevance threshold** (rerank score ≥ -9.5) was calibrated on a handful of queries. Cross-encoder scores are reliable for ordering and less reliable as absolute cut-offs, so the threshold is adjustable in the UI.
- Re-indexing adds and updates chunks but does **not remove** chunks of deleted files.
- On one Apple Silicon machine, PyTorch crashed with a bus error when running on memory-mapped safetensors weights. The model loaders copy the weights into regular memory as a workaround, which is harmless elsewhere.

---

## 🗺️ Roadmap

- [x] Hybrid retrieval, reranking, grounded answers
- [x] Benchmark with Recall@K, Precision@K, MRR, nDCG@K
- [x] Streamlit chat UI
- [x] Query rewriting
- [ ] Weighted RRF and BM25 tuning with a held-out query set
- [ ] Multi-query retrieval and metadata filters
- [ ] FastAPI backend
- [ ] Docker and CI

---

<div align="center">

**Built with** Python · sentence-transformers · Qdrant · rank-bm25 · Ollama · Streamlit · pytest

⭐ If this was useful, a star helps others find it.

</div>

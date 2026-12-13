import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from src.pipeline.rag_pipeline import RAGPipeline
from src.ingestion.corpus import load_corpus_chunks, DOCUMENT_DIR, EXTENSIONS
from src.embeddings.embedding_model import EmbeddingEngine
from src.vectorstore.qdrant_store import QdrantStore

st.set_page_config(page_title="RAGX", page_icon="🔎", layout="wide")

st.markdown(
    """
<style>
.hero {background: linear-gradient(135deg,#7c5cff 0%,#00c2ff 100%);
       padding: 1.4rem 1.8rem; border-radius: 16px; margin-bottom: 1rem;}
.hero h1 {margin: 0; color: white; font-size: 2.2rem;}
.hero p {margin: .2rem 0 .8rem 0; color: rgba(255,255,255,.9);}
.pipe span {background: rgba(255,255,255,.2); color: white; padding: 3px 10px;
            border-radius: 999px; font-size: .8rem; margin: 0 4px;}
.badge {color: white; padding: 2px 10px; border-radius: 999px;
        font-size: .75rem; font-weight: 600; margin-right: 6px;}
.chip {background: #2a3045; color: #cfd3e6; padding: 2px 10px;
       border-radius: 999px; font-size: .75rem; margin-right: 6px;}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading models and index...")
def get_pipeline():
    # Cached so Qdrant's single-process lock is taken only once
    return RAGPipeline.from_default()


def reindex() -> int:
    try:
        pipeline = get_pipeline()
    except RuntimeError as error:
        if "already accessed" in str(error):
            st.error(
                "Another RAGX process is using the index. Stop other Streamlit "
                "or script processes, then reload this page."
            )
            st.stop()
        raise    pipeline.close()  # release Qdrant's lock before re-indexing

    chunks = load_corpus_chunks()
    engine = EmbeddingEngine()
    embeddings = engine.embed_documents([c.text for c in chunks])
    store = QdrantStore(collection_name="ragx_documents", vector_size=engine.dimension)
    try:
        store.add_chunks(chunks=chunks, embeddings=embeddings)
    finally:
        store.close()

    get_pipeline.clear()  # next call builds a fresh pipeline over the new index
    return len(chunks)


def score_style(score: float):
    if score >= 0:
        return "#22c55e", "High"
    if score >= -9.5:
        return "#f59e0b", "Medium"
    return "#ef4444", "Low"


def render_sources(sources):
    st.caption("Sources")
    for s in sources:
        color, label = score_style(s["rerank_score"])
        title = f"[{s['index']}] {s['source']} · rerank {s['rerank_score']:.2f}"
        with st.expander(title):
            st.markdown(
                f'<span class="badge" style="background:{color}">{label} relevance</span>'
                f'<span class="chip">Dense rank: {s["dense_rank"]}</span>'
                f'<span class="chip">BM25 rank: {s["sparse_rank"]}</span>',
                unsafe_allow_html=True,
            )
            st.write(s["text"])

# ---- Sidebar ----
st.sidebar.title("RAGX")
st.sidebar.caption("Hybrid retrieval · cross-encoder reranking · local LLM")

uploads = st.sidebar.file_uploader(
    "Upload documents",
    type=[e.lstrip(".") for e in sorted(EXTENSIONS)],
    accept_multiple_files=True,
)
if uploads and st.sidebar.button("Save & index"):
    DOCUMENT_DIR.mkdir(parents=True, exist_ok=True)
    for f in uploads:
        (DOCUMENT_DIR / Path(f.name).name).write_bytes(f.getbuffer())
    with st.spinner("Indexing..."):
        n = reindex()
    st.sidebar.success(f"Indexed {n} chunks")
    st.rerun()

st.sidebar.subheader("Retrieval settings")
candidate_k = st.sidebar.slider("Candidates (hybrid)", 5, 30, 10)
top_k = st.sidebar.slider("Passages sent to the LLM", 1, 5, 3)
min_score = st.sidebar.slider("Relevance threshold (rerank score)", -15.0, 5.0, -9.5, 0.5)
rewrite = st.sidebar.checkbox("Rewrite vague questions (uses chat history)", value=True)

if st.sidebar.button("Clear chat"):
    st.session_state.messages = []
    st.rerun()

# ---- Chat ----
st.markdown(
    """
<div class="hero">
  <h1>🔎 RAGX</h1>
  <p>Ask your documents. Answers are grounded in the sources and cited.</p>
  <div class="pipe"><span>Dense</span>+<span>BM25</span> → <span>RRF</span> → <span>Cross-encoder</span> → <span>Local LLM</span></div>
</div>
""",
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []

if not st.session_state.messages:
    st.caption("Try an example")
    examples = [
        "How many annual paid leave days are available?",
        "Can I claim back the cost of drinks?",
        "What is the company's stock option vesting schedule?",
    ]
    for col, ex in zip(st.columns(3), examples):
        if col.button(ex, use_container_width=True):
            st.session_state.pending = ex
            st.rerun()

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            render_sources(m["sources"])

typed = st.chat_input("Ask a question about your documents")
question = st.session_state.pop("pending", None) or typed

if question:
    history = [m["content"] for m in st.session_state.messages if m["role"] == "user"][-3:]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    pipeline = get_pipeline()
    pipeline.candidate_k = candidate_k
    pipeline.top_k = top_k
    pipeline.min_rerank_score = min_score
    pipeline.rewrite_queries = rewrite

    with st.chat_message("assistant"):
        try:
            with st.spinner("Retrieving, reranking and generating..."):
                response = pipeline.query(question, history=history)
        except RuntimeError as error:
            st.error(str(error))  # e.g. Ollama is not running
            st.stop()

        if response.search_query != question:
            st.caption(f"Searched for: {response.search_query}")
        st.markdown(response.answer)
        sources = [asdict(s) for s in response.sources]
        if sources:
            render_sources(sources)
        else:
            st.caption(
                "No passage passed the relevance threshold. "
                f"Top rerank scores: {[round(x, 2) for x in response.top_scores]}"
            )

    st.session_state.messages.append(
        {"role": "assistant", "content": response.answer, "sources": sources}
    )
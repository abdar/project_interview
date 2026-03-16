import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from rag_pipeline import RAGPipeline
from retriever import HybridRetriever

load_dotenv()

BASE_DIR = Path(__file__).resolve().parents[1]
INDEX_DIR = BASE_DIR / "vector_store"
DOCSTORE_PATH = INDEX_DIR / "docstore.jsonl"
DEFAULT_MODEL_NAME = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
DEFAULT_EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
DEFAULT_TOP_K = int(os.getenv("RAG_TOP_K", "8"))
DEFAULT_ALPHA = float(os.getenv("RAG_ALPHA", "0.6"))

st.set_page_config(
    page_title="Thai Securities Research Q&A",
    page_icon="📈",
    layout="wide",
)

st.markdown(
    """
<style>
@import url("https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Noto+Sans+Thai:wght@400;500;600;700&display=swap");

html, body, [class*="st-"] {
    font-family: "Inter", "Noto Sans Thai", sans-serif;
}

.stApp {
    background: linear-gradient(180deg, #ffffff 0%, #f7f7f8 100%);
    color: #0f1115 !important;
}

.stApp p,
.stApp span,
.stApp label,
.stApp li,
.stApp div {
    color: #0f1115;
}

[data-testid="stMarkdownContainer"] * {
    color: #0f1115 !important;
}

.block-container {
    max-width: 900px;
    padding-top: 2rem;
}

.hero {
    background: linear-gradient(135deg, #ffffff 0%, #f2f2f4 100%);
    border: 1px solid #e7e7ea;
    border-radius: 16px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 1rem;
}

.hero h1 {
    margin: 0;
    font-size: 2.25rem;
    line-height: 1.15;
    letter-spacing: -0.02em;
    color: #0f1115;
}

.hero p {
    margin: 0.4rem 0 0 0;
    color: #525866;
    font-size: 1rem;
}

.status-pill {
    display: inline-block;
    border: 1px solid #dfe1e6;
    border-radius: 999px;
    padding: 0.35rem 0.7rem;
    font-size: 0.9rem;
    color: #252b37;
    background: #ffffff;
}

.status-pill-ready {
    background: #e8f7ee;
    border-color: #b7e4c7;
    color: #1f6f43;
}

.status-pill-not-ready {
    background: #f8f9fb;
    border-color: #e4e7ec;
    color: #475467;
}

[data-testid="stChatInput"] textarea {
    border: 1px solid #d9dde6;
    border-radius: 12px;
    color: #0f1115 !important;
    background: #ffffff !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #667085 !important;
}

.stButton > button {
    border: 1px solid #d9dde6;
    border-radius: 12px;
    background: #ffffff;
    color: #101828 !important;
}

.stButton > button p,
.stButton > button span {
    color: #101828 !important;
}

.stButton > button:hover {
    border-color: #98a2b3;
}

[data-testid="stChatMessage"] {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 14px;
    padding: 0.2rem 0.7rem;
    margin-bottom: 0.55rem;
}

[data-testid="stChatMessage"] p {
    font-size: 1rem;
    line-height: 1.6;
    color: #0f1115 !important;
}

.example-label {
    margin-top: 0.5rem;
    margin-bottom: 0.35rem;
    color: #525866;
    font-size: 0.9rem;
}
</style>
""",
    unsafe_allow_html=True,
)

if "retriever" not in st.session_state:
    st.session_state.retriever = None
if "pipeline" not in st.session_state:
    st.session_state.pipeline = None
if "index_ready" not in st.session_state:
    st.session_state.index_ready = False
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


def initialize_retriever() -> HybridRetriever:
    return HybridRetriever(
        persist_dir=INDEX_DIR,
        collection_name="thai_securities",
        embedding_model=DEFAULT_EMBEDDING_MODEL,
    )


def ensure_pipeline_loaded() -> None:
    if st.session_state.pipeline is not None:
        return
    if not DOCSTORE_PATH.exists():
        return

    retriever = initialize_retriever()
    if retriever.document_count() == 0:
        return

    st.session_state.retriever = retriever
    st.session_state.pipeline = RAGPipeline(retriever, model_name=DEFAULT_MODEL_NAME)
    st.session_state.index_ready = True


ensure_pipeline_loaded()

st.markdown(
    """
<div class="hero">
  <h1>Thai Securities Research Q&amp;A</h1>
  <p>Instantly find answers across market analysis reports, investment recommendations, and regulatory updates — powered by AI.</p>
</div>
""",
    unsafe_allow_html=True,
)

left, right = st.columns([3, 1])
with left:
    status_text = "Index Ready" if st.session_state.index_ready else "Index Not Ready"
    status_class = "status-pill-ready" if st.session_state.index_ready else "status-pill-not-ready"
    st.markdown(
        f"<span class='status-pill {status_class}'>{status_text}</span>",
        unsafe_allow_html=True,
    )
with right:
    if st.button("Clear chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

if not os.getenv("OPENROUTER_API_KEY"):
    st.warning("OPENROUTER_API_KEY is missing")

if st.session_state.pipeline is None:
    st.info("Build the index first: python app/build_index.py")

for message in st.session_state.chat_history:
    avatar = "👤" if message["role"] == "user" else "🤖"
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])

prompt = st.chat_input("Ask anything... ")

if prompt:
    st.session_state.chat_history.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="👤"):
        st.markdown(prompt)

    if not st.session_state.pipeline:
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown("Build the index first: python app/build_index.py")
        st.session_state.chat_history.append(
            {
                "role": "assistant",
                "content": "Build the index first: python app/build_index.py",
            }
        )
        st.rerun()

    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("Thinking..."):
            result = st.session_state.pipeline.answer_question(
                query=prompt,
                top_k=DEFAULT_TOP_K,
                alpha=DEFAULT_ALPHA,
            )
        st.markdown(result["answer"])

    st.session_state.chat_history.append(
        {
            "role": "assistant",
            "content": result["answer"],
        }
    )
    st.rerun()

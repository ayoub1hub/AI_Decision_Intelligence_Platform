"""Ask questions over the configured RAG data source."""

from __future__ import annotations

import logging

import streamlit as st
import yaml
from pydantic import ValidationError

from rag_engine.config import load_config
from rag_engine.logging_config import setup_logging
from rag_engine.pipeline import RAGPipeline

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------
# Page config
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="RAG Engine",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ----------------------------------------------------------------------
# Cache the pipeline (load once per session)
# ----------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading RAG pipeline...")
def get_pipeline(config_path: str = "configs/dev.yaml") -> RAGPipeline:
    """Load the RAG pipeline once and cache it across reruns."""
    setup_logging(level="INFO")
    return RAGPipeline.from_config(config_path)


# ----------------------------------------------------------------------
# Sidebar: settings
# ----------------------------------------------------------------------
with st.sidebar:
    st.title("⚙️ Settings")

    config_path = st.text_input("Config file", value="configs/dev.yaml")
    try:
        config = load_config(config_path)
    except (OSError, ValueError, ValidationError, yaml.YAMLError) as exc:
        st.error(f"❌ Failed to load config: {exc}")
        st.stop()

    personal_source = config.retriever.source == "knowledge_base"
    source_description = "your local Knowledge Base" if personal_source else "your arXiv collection"

    st.markdown("---")
    st.subheader("Retrieval")

    top_k = st.slider(
        "Top-K documents",
        min_value=1,
        max_value=15,
        value=8,
    )

    if personal_source:
        label_filter = None
        st.caption("Retrieving from your local Knowledge Base")
    else:
        label_filter = st.selectbox(
            "Category filter",
            options=[None, "cs.LG", "cs.CL", "cs.CV", "cs.AI", "cs.NE"],
            format_func=lambda x: "All" if x is None else x,
        )

    st.markdown("---")
    st.subheader("About")
    st.caption(
        "Retrieval-Augmented Generation over "
        f"{source_description}. Powered by Sentence Transformers and your configured LLM."
    )


# ----------------------------------------------------------------------
# Main area
# ----------------------------------------------------------------------
st.title("🔎 RAG Engine")
st.caption(f"Ask questions about {source_description}.")

# Load pipeline
try:
    pipeline = get_pipeline(config_path)
    st.success(
        f"✅ Pipeline loaded — model: `{pipeline.llm.model}` "
        f"({pipeline.document_count} documents)"
    )
except Exception as exc:  # noqa: BLE001 - render pipeline startup errors in the app
    st.error(f"❌ Failed to load pipeline: {exc}")
    st.stop()


# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

# Chat input
if query := st.chat_input(f"Ask a question about {source_description}..."):
    st.session_state.messages.append({"role": "user", "content": query})
    st.chat_message("user").write(query)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer = pipeline.ask(query, top_k=top_k, label_filter=label_filter)
        st.markdown(answer.text)

        st.caption(f"Sources: {len(answer.sources)} | Tokens: {answer.tokens_total}")
        with st.expander("📚 Sources"):
            for i, doc in enumerate(answer.sources, 1):
                st.markdown(f"[{i}] [{doc.label}] {doc.title[:80]}")

    st.session_state.messages.append({"role": "assistant", "content": answer.text})


# ----------------------------------------------------------------------
# Footer
# ----------------------------------------------------------------------
st.markdown("---")
st.caption(
    "RAG Engine — AI Decision Intelligence Platform | "
    f"Model: `{pipeline.llm.model}` | "
    f"Source: `{pipeline.source}` | Documents: `{pipeline.document_count}`"
)

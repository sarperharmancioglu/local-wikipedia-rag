"""Streamlit chat interface for local Wikipedia RAG."""

from __future__ import annotations

import streamlit as st

from src.config import GEN_MODEL, ensure_dirs
from src.rag_pipeline import RAGPipeline


ensure_dirs()
st.set_page_config(page_title="Local Wikipedia RAG Assistant", layout="wide")
st.title("Local Wikipedia RAG Assistant")

if "rag" not in st.session_state:
    st.session_state.rag = RAGPipeline()
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_result" not in st.session_state:
    st.session_state.last_result = None

with st.sidebar:
    st.subheader("Settings")
    st.write(f"Model: `{GEN_MODEL}`")
    top_k = st.slider("Number of retrieved chunks", min_value=1, max_value=10, value=5, step=1)
    show_context = st.checkbox("Show retrieved context", value=False)

    st.markdown("---")
    st.subheader("About")
    st.write(
        "This app retrieves relevant Wikipedia chunks from a local vector database "
        "and asks a local Ollama model to answer using only that context."
    )
    st.info("Everything runs locally on your machine.")

    if st.button("Clear chat history", use_container_width=True):
        st.session_state.messages = []
        st.session_state.last_result = None
        st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

with st.form("question_form", clear_on_submit=True):
    user_query = st.text_input("Ask a question", placeholder="Example: Where is the Taj Mahal located?")
    submitted = st.form_submit_button("Ask")

if submitted and user_query.strip():
    question = user_query.strip()
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    response = st.session_state.rag.answer_question(
        question,
        show_context=show_context,
        top_k=top_k,
    )
    st.session_state.last_result = response
    st.session_state.messages.append({"role": "assistant", "content": response["answer"]})

    with st.chat_message("assistant"):
        st.markdown(response["answer"])

if show_context and st.session_state.last_result is not None:
    st.markdown("### Retrieved Context")
    chunks = st.session_state.last_result.get("source_chunks", [])
    if not chunks:
        st.caption("No context chunks were returned for the last question.")
    else:
        for idx, chunk in enumerate(chunks, start=1):
            header = (
                f"{idx}. {chunk.get('entity_name', 'Unknown')} "
                f"({chunk.get('entity_type', 'unknown')}) | "
                f"score={float(chunk.get('score', 0.0)):.3f}"
            )
            with st.expander(header):
                st.write(chunk.get("text", ""))
                source_url = chunk.get("source_url", "")
                if source_url:
                    st.caption(source_url)

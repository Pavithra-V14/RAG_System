"""Streamlit frontend for the production RAG system.

Run with:  streamlit run app.py
"""
import os
import tempfile
import streamlit as st
from dotenv import load_dotenv
load_dotenv(override=True)
from config import settings
from docstore import docstore
from ingestion.graph import run_ingestion_pipeline
from retrieval.graph import ask_question

st.set_page_config(page_title="Enterprise Multimodal RAG", page_icon="📚", layout="wide")
if "messages" not in st.session_state:
    st.session_state.messages = []
if "session_id" not in st.session_state:
    st.session_state.session_id = os.urandom(8).hex()

# ----------------------------------------------------------------------
# Sidebar — document management & settings
# ----------------------------------------------------------------------
with st.sidebar:
    st.title("📚 RAG Control Panel")

    st.subheader("Upload a document")
    uploaded = st.file_uploader("PDF file", type=["pdf"])

    if "ingesting" not in st.session_state:
        st.session_state.ingesting = False

    ingest_clicked = st.button(
        "Ingest document",
        type="primary",
        use_container_width=True,
        disabled=st.session_state.ingesting or not uploaded,
    )

    if uploaded and ingest_clicked and not st.session_state.ingesting:
        st.session_state.ingesting = True
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded.read())
            tmp_path = tmp.name

        progress = st.empty()
        progress.info("Running ingestion pipeline: partition → chunk → summarize tables/images → embed…")
        try:
            result = run_ingestion_pipeline(tmp_path, source_file=uploaded.name)
            if result.get("error"):
                progress.error(f"Ingestion failed: {result['error']}")
            else:
                progress.success(f"Ingested '{uploaded.name}' — {result.get('num_chunks', 0)} chunks indexed.")
        finally:
            os.remove(tmp_path)
            st.session_state.ingesting = False

    st.divider()
    st.subheader("Indexed documents")
    docs = docstore.list_documents()
    if not docs:
        st.caption("No documents indexed yet.")
    for d in docs:
        status_icon = {"completed": "✅", "processing": "⏳", "failed": "❌"}.get(d["status"], "•")
        st.caption(f"{status_icon} **{d['source_file']}** — {d['num_chunks']} chunks ({d['status']})")

    st.divider()
    st.subheader("Retrieval settings")
    top_k = st.slider("Top K", 1, 10, settings.top_k)
    fetch_k = st.slider("Fetch K (before rerank)", top_k, 50, settings.fetch_k)

    st.divider()
    if st.button("Clear chat history", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ----------------------------------------------------------------------
# Main — chat interface
# ----------------------------------------------------------------------
st.title("Enterprise Multimodal RAG Assistant")
st.caption(
    "Text is retrieved verbatim from source documents. Tables and images are "
    "summarized for search, but original content is always preserved and "
    "available below each answer."
)

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("warnings"):
            for w in msg["warnings"]:
                st.warning(w)
        if msg.get("sources"):
            with st.expander(f"📎 {len(msg['sources'])} source(s)"):
                for i, src in enumerate(msg["sources"], 1):
                    pages = ", ".join(str(p) for p in (src.get("page_numbers") or []))
                    st.markdown(
                        f"**Source {i}** — `{src.get('source_file')}` "
                        f"(page {pages or 'n/a'}, type: {src.get('chunk_type')})"
                    )
                    st.text(src.get("preview", ""))
                    for t_idx, table_html in enumerate(src.get("tables", [])):
                        st.markdown(f"_Table {t_idx + 1}_")
                        st.markdown(table_html, unsafe_allow_html=True)
                    for img_path in src.get("image_paths", []):
                        if os.path.exists(img_path):
                            st.image(img_path, use_container_width=True)
                    st.divider()

query = st.chat_input("Ask a question about your indexed documents…")
if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            state = ask_question(query, session_id=st.session_state.session_id)

        if state.get("blocked"):
            st.error(state["block_reason"])
            st.session_state.messages.append({"role": "assistant", "content": state["block_reason"]})
        else:
            answer = state.get("answer", "I'm not sure how to answer that.")
            st.markdown(answer)

            warnings = (state.get("input_warnings") or []) + (state.get("output_warnings") or [])
            for w in warnings:
                st.warning(w)

            sources = state.get("sources", [])
            if sources:
                with st.expander(f"📎 {len(sources)} source(s)"):
                    for i, src in enumerate(sources, 1):
                        pages = ", ".join(str(p) for p in (src.get("page_numbers") or []))
                        st.markdown(
                            f"**Source {i}** — `{src.get('source_file')}` "
                            f"(page {pages or 'n/a'}, type: {src.get('chunk_type')})"
                        )
                        st.text(src.get("preview", ""))
                        for t_idx, table_html in enumerate(src.get("tables", [])):
                            st.markdown(f"_Table {t_idx + 1}_")
                            st.markdown(table_html, unsafe_allow_html=True)
                        for img_path in src.get("image_paths", []):
                            if os.path.exists(img_path):
                                st.image(img_path, use_container_width=True)
                        st.divider()

            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "warnings": warnings, "sources": sources}
            )

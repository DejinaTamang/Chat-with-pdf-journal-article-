"""Streamlit UI.   streamlit run app.py"""
import os
import tempfile

import streamlit as st

from rag import config
from rag.embeddings import FastEmbedder
from rag.llm import GroqLLM
from rag.pipeline import RAGPipeline

st.set_page_config(page_title="RAG with Groq", layout="wide")
st.title("📄 Chat with your documents")


@st.cache_resource(show_spinner="Loading embedding model (first run downloads it)…")
def get_embedder():
    return FastEmbedder(config.EMBED_MODEL)


files = st.sidebar.file_uploader("Documents", type=["pdf", "txt", "md"], accept_multiple_files=True)
if st.sidebar.button("Index documents") and files:
    workdir = tempfile.mkdtemp()
    paths = []
    for f in files:
        path = os.path.join(workdir, f.name)   # keep the original name for citations
        with open(path, "wb") as out:
            out.write(f.getvalue())
        paths.append(path)
    llm = GroqLLM() if os.getenv("GROQ_API_KEY") else None
    pipe = RAGPipeline(get_embedder(), llm=llm)
    with st.spinner("Chunking and embedding…"):
        count = pipe.ingest(paths)
    st.session_state["pipe"] = pipe
    st.sidebar.success(f"Indexed {count} chunks")

if not os.getenv("GROQ_API_KEY"):
    st.sidebar.warning("GROQ_API_KEY not set: answers will show retrieved passages only.")

pipe = st.session_state.get("pipe")
if pipe is None:
    st.info("Upload documents in the sidebar and click **Index documents**.")
else:
    question = st.text_input("Ask a question", placeholder="What does the report say about revenue?")
    if st.button("Ask") and question:
        answer = pipe.ask(question)
        st.markdown(answer.text)
        st.subheader("Sources")
        for s in answer.sources:
            with st.expander(f"[{s.number}] {s.label} · score {s.score:.2f}"):
                st.write(s.chunk.text)

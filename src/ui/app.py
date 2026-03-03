"""Streamlit main entry point for the Local Agentic GraphRAG system."""

import src  # noqa: F401 — applies SSL fix for corporate proxies

import streamlit as st


def init_session_state():
    """Initialize session state variables."""
    defaults = {
        "messages": [],
        "settings": None,
        "pipeline": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

    if st.session_state.settings is None:
        from src.config.settings import AppSettings

        st.session_state.settings = AppSettings()

    if st.session_state.pipeline is None:
        from src.ingestion.pipeline import IngestionPipeline

        st.session_state.pipeline = IngestionPipeline(st.session_state.settings)


def main():
    st.set_page_config(
        page_title="Local Agentic GraphRAG",
        page_icon="🔍",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    init_session_state()

    st.sidebar.title("Local Agentic GraphRAG")
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Navigation**")
    st.sidebar.page_link("app.py", label="Home")
    st.sidebar.page_link("pages/1_Chat.py", label="Chat")
    st.sidebar.page_link("pages/2_Documents.py", label="Documents")
    st.sidebar.page_link("pages/3_Knowledge_Graph.py", label="Knowledge Graph")
    st.sidebar.page_link("pages/4_Settings.py", label="Settings")

    st.title("Local Agentic GraphRAG")
    st.markdown(
        """
        Welcome to the **Local Agentic GraphRAG** system — a fully local RAG pipeline combining:

        - **Microsoft GraphRAG** for knowledge graph extraction
        - **ChromaDB** for vector similarity search
        - **BM25** for keyword search
        - **LangGraph** for agentic orchestration (Adaptive + Corrective + Self-Reflective RAG)
        - **Ollama** for 100% local LLM inference

        ### Getting Started
        1. Go to **Settings** to verify Ollama is running
        2. Go to **Documents** to upload your files
        3. Go to **Chat** to ask questions about your documents
        4. Go to **Knowledge Graph** to visualize extracted entities
        """
    )

    # Quick stats
    pipeline = st.session_state.pipeline
    stats = pipeline.get_stats()
    col1, col2, col3 = st.columns(3)
    col1.metric("Chunks in ChromaDB", stats["chroma_count"])
    col2.metric("Docs Staged for GraphRAG", stats["graphrag_input_count"])
    col3.metric("GraphRAG Index", "Built" if stats["graphrag_index_exists"] else "Not Built")


if __name__ == "__main__":
    main()

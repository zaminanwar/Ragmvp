"""Settings page: Ollama status, model info, ChromaDB stats, diagnostics."""

import streamlit as st

from src.utils.async_utils import run_async

if "settings" not in st.session_state:
    from src.config.settings import AppSettings

    st.session_state.settings = AppSettings()
if "pipeline" not in st.session_state:
    from src.ingestion.pipeline import IngestionPipeline

    st.session_state.pipeline = IngestionPipeline(st.session_state.settings)

settings = st.session_state.settings
pipeline = st.session_state.pipeline

st.title("Settings & Diagnostics")

# --- Ollama Status ---
st.header("Ollama Status")
if st.button("Check Ollama Connection"):
    with st.spinner("Checking..."):
        from src.models.ollama_models import check_ollama_health

        health = run_async(check_ollama_health(settings.ollama.base_url))
        if health["status"] == "ok":
            st.success(f"Ollama is running ({len(health['models'])} models available)")
            for model in health["models"]:
                chat_match = settings.ollama.chat_model in model
                embed_match = settings.ollama.embedding_model in model
                icon = "✅" if (chat_match or embed_match) else "📦"
                st.text(f"  {icon} {model}")

            # Check required models
            models_str = " ".join(health["models"])
            if settings.ollama.chat_model not in models_str:
                st.warning(f"Chat model '{settings.ollama.chat_model}' not found. Run: ollama pull {settings.ollama.chat_model}")
            if settings.ollama.embedding_model not in models_str:
                st.warning(f"Embedding model '{settings.ollama.embedding_model}' not found. Run: ollama pull {settings.ollama.embedding_model}")
        else:
            st.error(f"Cannot connect to Ollama: {health['error']}")
            st.info("Start Ollama with: `ollama serve`")

# --- Current Configuration ---
st.header("Current Configuration")
col1, col2 = st.columns(2)
with col1:
    st.subheader("Ollama")
    st.text(f"Base URL: {settings.ollama.base_url}")
    st.text(f"Chat Model: {settings.ollama.chat_model}")
    st.text(f"Embedding Model: {settings.ollama.embedding_model}")
    st.text(f"Context Window: {settings.ollama.num_ctx}")
    st.text(f"Temperature: {settings.ollama.temperature}")

with col2:
    st.subheader("Ingestion")
    st.text(f"Chunk Size: {settings.ingestion.chunk_size}")
    st.text(f"Chunk Overlap: {settings.ingestion.chunk_overlap}")
    st.text(f"Supported Types: {', '.join(settings.ingestion.supported_extensions)}")

# --- ChromaDB Stats ---
st.header("ChromaDB")
stats = pipeline.get_stats()
st.metric("Total Chunks", stats["chroma_count"])

# --- GraphRAG Stats ---
st.header("GraphRAG")
st.text(f"Input Directory: {settings.graphrag.input_dir}")
st.text(f"Output Directory: {settings.graphrag.output_dir}")
st.metric("Staged Documents", stats["graphrag_input_count"])
st.metric("Index Status", "Built" if stats["graphrag_index_exists"] else "Not Built")

# --- Agent Settings ---
st.header("Agent Pipeline")
st.text(f"Max Retries: {settings.agent.max_retries}")
st.text(f"Relevance Threshold: {settings.agent.relevance_threshold}")

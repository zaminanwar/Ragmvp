"""Document management: upload, list, and trigger GraphRAG indexing."""

import streamlit as st

from src.utils.async_utils import run_async

if "settings" not in st.session_state:
    from src.config.settings import AppSettings

    st.session_state.settings = AppSettings()
if "pipeline" not in st.session_state:
    from src.ingestion.pipeline import IngestionPipeline

    st.session_state.pipeline = IngestionPipeline(st.session_state.settings)

st.title("Document Management")

pipeline = st.session_state.pipeline

# --- Upload Section ---
st.header("Upload Documents")
uploaded_files = st.file_uploader(
    "Upload documents (PDF, DOCX, TXT, HTML, MD, CSV)",
    accept_multiple_files=True,
    type=["pdf", "docx", "txt", "html", "md", "csv"],
)

if uploaded_files:
    if st.button("Process Uploaded Files", type="primary"):
        progress = st.progress(0)
        results = []
        for i, f in enumerate(uploaded_files):
            with st.spinner(f"Processing {f.name}..."):
                try:
                    result = pipeline.ingest_uploaded(f.read(), f.name)
                    results.append(result)
                    st.success(
                        f"{f.name}: {result['chunk_count']} chunks indexed"
                    )
                except Exception as e:
                    st.error(f"{f.name}: {e}")
            progress.progress((i + 1) / len(uploaded_files))

        if results:
            total_chunks = sum(r["chunk_count"] for r in results)
            st.info(f"Total: {len(results)} files, {total_chunks} chunks indexed to ChromaDB")

# --- Stats ---
st.header("Ingestion Stats")
stats = pipeline.get_stats()
col1, col2, col3 = st.columns(3)
col1.metric("Chunks in ChromaDB", stats["chroma_count"])
col2.metric("Docs for GraphRAG", stats["graphrag_input_count"])
col3.metric("GraphRAG Index", "Built" if stats["graphrag_index_exists"] else "Not Built")

# --- GraphRAG Indexing ---
st.header("Knowledge Graph Indexing")
st.markdown(
    "Build the knowledge graph from all staged documents. "
    "This extracts entities, relationships, and community structure."
)

if stats["graphrag_input_count"] == 0:
    st.warning("No documents staged. Upload documents first.")
else:
    if st.button("Build Knowledge Graph", type="primary"):
        with st.spinner("Running GraphRAG indexing pipeline... This may take several minutes."):
            try:
                success = run_async(pipeline.trigger_graph_indexing())
                if success:
                    st.success("Knowledge graph built successfully!")
                    st.rerun()
                else:
                    st.error("GraphRAG indexing failed. Check the logs.")
            except Exception as e:
                st.error(f"GraphRAG indexing error: {e}")

# --- Clear Data ---
st.header("Data Management")
col1, col2 = st.columns(2)
with col1:
    if st.button("Clear ChromaDB", type="secondary"):
        pipeline.vector_indexer.delete_collection()
        st.success("ChromaDB collection cleared.")
        st.rerun()
with col2:
    if st.button("Clear GraphRAG Index", type="secondary"):
        pipeline.graph_indexer.clear_index()
        st.success("GraphRAG index cleared.")
        st.rerun()

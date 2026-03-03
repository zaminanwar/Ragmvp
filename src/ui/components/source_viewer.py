"""Source document rendering component."""

import streamlit as st


def render_sources(sources: list[dict]):
    """Render a list of source documents."""
    if not sources:
        st.info("No sources available.")
        return

    for i, src in enumerate(sources):
        source_name = src.get("metadata", {}).get("source", "unknown")
        score = src.get("rrf_score") or src.get("score", 0)
        retrieval_source = src.get("source", "unknown")

        with st.expander(f"[{i+1}] {source_name} (score: {score:.3f}, via {retrieval_source})"):
            st.text(src["text"])

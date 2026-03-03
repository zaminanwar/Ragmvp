"""Chat message component with expandable sources."""

import streamlit as st


def render_message(msg: dict):
    """Render a chat message with optional sources and trace."""
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"Sources ({len(msg['sources'])})"):
                for i, src in enumerate(msg["sources"]):
                    source_name = src.get("metadata", {}).get("source", "unknown")
                    st.markdown(f"**[{i+1}] {source_name}**")
                    text = src["text"]
                    st.text(text[:300] + "..." if len(text) > 300 else text)
        if msg.get("trace"):
            with st.expander("Agent Trace"):
                for step in msg["trace"]:
                    st.text(f"  → {step}")

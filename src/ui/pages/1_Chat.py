"""Chat interface with source citations and agent trace."""

import streamlit as st

from src.utils.async_utils import run_async

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "settings" not in st.session_state:
    from src.config.settings import AppSettings

    st.session_state.settings = AppSettings()

st.title("Chat")

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"Sources ({len(msg['sources'])})"):
                for i, src in enumerate(msg["sources"]):
                    source_name = src.get("metadata", {}).get("source", "unknown")
                    st.markdown(f"**[{i+1}] {source_name}**")
                    st.text(src["text"][:300] + "..." if len(src["text"]) > 300 else src["text"])
        if msg.get("trace"):
            with st.expander("Agent Trace"):
                for step in msg["trace"]:
                    st.text(f"  → {step}")

# Chat input
if prompt := st.chat_input("Ask a question about your documents..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                from src.agent.graph import run_agent

                result = run_async(run_agent(prompt, st.session_state.settings))

                answer = result.get("generation", "I couldn't generate an answer.")
                sources = result.get("sources", [])
                trace = result.get("agent_trace", [])

                st.markdown(answer)

                if sources:
                    with st.expander(f"Sources ({len(sources)})"):
                        for i, src in enumerate(sources):
                            source_name = src.get("metadata", {}).get("source", "unknown")
                            st.markdown(f"**[{i+1}] {source_name}**")
                            st.text(
                                src["text"][:300] + "..."
                                if len(src["text"]) > 300
                                else src["text"]
                            )

                if trace:
                    with st.expander("Agent Trace"):
                        for step in trace:
                            st.text(f"  → {step}")

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                    "trace": trace,
                })
            except Exception as e:
                error_msg = f"Error: {e}"
                st.error(error_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_msg,
                })

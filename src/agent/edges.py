"""Conditional edge functions for the LangGraph agentic RAG pipeline."""

from src.config.settings import AppSettings


def should_generate_or_rewrite(state: dict, settings: AppSettings) -> str:
    """After grading, decide whether to generate or rewrite the query."""
    if state.get("documents_relevant", False):
        return "generate"
    if state.get("retrieval_attempts", 0) >= settings.agent.max_retries:
        return "generate"  # give up and generate with what we have
    return "rewrite"


def should_return_or_regenerate(state: dict, settings: AppSettings) -> str:
    """After hallucination check, decide whether to return or regenerate."""
    if state.get("answer_grounded", True):
        return "end"
    # Count how many times we've already generated (each generate adds one trace entry)
    gen_count = sum(1 for t in state.get("agent_trace", []) if t == "generate")
    if gen_count >= 2:
        return "end"  # accept after 2 attempts to avoid infinite loop
    return "regenerate"

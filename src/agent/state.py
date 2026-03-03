"""LangGraph agent state definition."""

from typing import Annotated

from typing_extensions import TypedDict


def _append_docs(existing: list[dict], new: list[dict]) -> list[dict]:
    """Reducer that appends new documents to existing list."""
    return existing + new


class AgentState(TypedDict):
    """State passed through the agentic RAG pipeline."""

    question: str
    query_type: str  # vector, graph, keyword, hybrid
    documents: Annotated[list[dict], _append_docs]
    retrieval_attempts: int
    generation: str
    documents_relevant: bool
    answer_grounded: bool
    rewritten_question: str
    sources: list[dict]
    search_mode_used: str
    agent_trace: list[str]  # track which nodes were visited

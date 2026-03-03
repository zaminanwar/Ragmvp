"""LangGraph agent state definition."""

import operator
from typing import Annotated

from typing_extensions import TypedDict


class AgentState(TypedDict):
    """State passed through the agentic RAG pipeline."""

    question: str
    query_type: str  # vector, graph, keyword, hybrid
    documents: list[dict]
    retrieval_attempts: int
    generation: str
    documents_relevant: bool
    answer_grounded: bool
    rewritten_question: str
    sources: list[dict]
    search_mode_used: str
    agent_trace: Annotated[list[str], operator.add]  # accumulate across nodes

"""LangGraph state machine assembly for the agentic RAG pipeline."""

from functools import partial

from langgraph.graph import END, StateGraph

from src.agent.edges import should_generate_or_rewrite, should_return_or_regenerate
from src.agent.nodes import (
    check_hallucination,
    generate,
    grade_documents,
    retrieve,
    rewrite_question,
    route_query,
)
from src.agent.state import AgentState
from src.config.settings import AppSettings


def build_graph(settings: AppSettings):
    """Build and compile the agentic RAG graph."""

    # Bind settings to each node/edge function
    _route = partial(route_query, settings=settings)
    _retrieve = partial(retrieve, settings=settings)
    _grade = partial(grade_documents, settings=settings)
    _generate = partial(generate, settings=settings)
    _hallucination = partial(check_hallucination, settings=settings)
    _rewrite = partial(rewrite_question, settings=settings)
    _should_gen = partial(should_generate_or_rewrite, settings=settings)
    _should_ret = partial(should_return_or_regenerate, settings=settings)

    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("route_query", _route)
    graph.add_node("retrieve", _retrieve)
    graph.add_node("grade_documents", _grade)
    graph.add_node("generate", _generate)
    graph.add_node("check_hallucination", _hallucination)
    graph.add_node("rewrite_question", _rewrite)

    # Edges
    graph.set_entry_point("route_query")
    graph.add_edge("route_query", "retrieve")
    graph.add_edge("retrieve", "grade_documents")

    # After grading: generate or rewrite
    graph.add_conditional_edges(
        "grade_documents",
        _should_gen,
        {"generate": "generate", "rewrite": "rewrite_question"},
    )

    # Rewrite loops back to retrieve
    graph.add_edge("rewrite_question", "retrieve")

    # After generation: check hallucination
    graph.add_edge("generate", "check_hallucination")

    # After hallucination check: end or regenerate
    graph.add_conditional_edges(
        "check_hallucination",
        _should_ret,
        {"end": END, "regenerate": "generate"},
    )

    return graph.compile()


async def run_agent(question: str, settings: AppSettings) -> dict:
    """Run the full agentic RAG pipeline on a question."""
    graph = build_graph(settings)

    initial_state = {
        "question": question,
        "query_type": "hybrid",
        "documents": [],
        "retrieval_attempts": 0,
        "generation": "",
        "documents_relevant": False,
        "answer_grounded": False,
        "rewritten_question": "",
        "sources": [],
        "search_mode_used": "",
        "agent_trace": [],
    }

    result = await graph.ainvoke(initial_state)
    return result

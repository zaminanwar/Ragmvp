"""LangGraph node functions for the agentic RAG pipeline."""

import json
import re

from langchain_core.messages import HumanMessage

from src.config.constants import (
    GENERATOR_PROMPT,
    GRADER_PROMPT,
    HALLUCINATION_PROMPT,
    REWRITE_PROMPT,
    ROUTER_PROMPT,
)
from src.config.settings import AppSettings
from src.models.ollama_models import get_chat_model
from src.retrieval.hybrid_retriever import HybridRetriever


def _is_ollama(settings: AppSettings) -> bool:
    return settings.llm.provider == "ollama"


def _prep_prompt(prompt: str, settings: AppSettings) -> str:
    """Prepend /no_think for qwen3 on Ollama; return as-is for OpenAI."""
    if _is_ollama(settings):
        return "/no_think\n" + prompt
    return prompt


def _clean_llm_output(text: str) -> str:
    """Strip <think>...</think> blocks from qwen3-style model output."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _parse_json(text: str) -> dict:
    """Best-effort JSON extraction from LLM output."""
    text = _clean_llm_output(text)
    # Try direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Try extracting JSON from markdown code block
    if "```" in text:
        for block in text.split("```"):
            block = block.strip().removeprefix("json").strip()
            try:
                return json.loads(block)
            except json.JSONDecodeError:
                continue
    # Try finding first { ... }
    start = text.find("{")
    end = text.rfind("}") + 1
    if start >= 0 and end > start:
        try:
            return json.loads(text[start:end])
        except json.JSONDecodeError:
            pass
    return {}


def route_query(state: dict, settings: AppSettings) -> dict:
    """Classify the query to determine retrieval strategy."""
    llm = get_chat_model(settings)
    prompt = _prep_prompt(ROUTER_PROMPT.format(question=state["question"]), settings)
    response = llm.invoke([HumanMessage(content=prompt)])
    parsed = _parse_json(response.content)
    mode = parsed.get("search_mode", "hybrid")
    if mode not in ("vector", "graph", "keyword", "hybrid"):
        mode = "hybrid"

    return {
        "query_type": mode,
        "search_mode_used": mode,
        "agent_trace": [f"route_query -> {mode}"],
    }


def retrieve(state: dict, settings: AppSettings) -> dict:
    """Retrieve documents using the hybrid retriever."""
    retriever = HybridRetriever(settings)
    query = state.get("rewritten_question") or state["question"]
    mode = state.get("query_type", "hybrid")
    docs = retriever.retrieve(query, mode=mode)
    attempts = state.get("retrieval_attempts", 0) + 1

    return {
        "documents": docs,
        "retrieval_attempts": attempts,
        "agent_trace": [f"retrieve ({mode}, {len(docs)} docs, attempt {attempts})"],
    }


def grade_documents(state: dict, settings: AppSettings) -> dict:
    """Grade each retrieved document for relevance."""
    llm = get_chat_model(settings)
    question = state.get("rewritten_question") or state["question"]
    docs = state.get("documents", [])

    # Grade all docs in parallel via batch
    prompts = [
        [HumanMessage(content=_prep_prompt(
            GRADER_PROMPT.format(question=question, document=doc["text"][:1000]), settings
        ))]
        for doc in docs
    ]
    responses = llm.batch(prompts) if prompts else []

    relevant_docs = []
    for doc, response in zip(docs, responses):
        parsed = _parse_json(response.content)
        if parsed.get("relevant", True):
            relevant_docs.append(doc)

    is_relevant = len(relevant_docs) >= 1

    return {
        "documents": relevant_docs,
        "documents_relevant": is_relevant,
        "sources": relevant_docs,
        "agent_trace": [f"grade_documents ({len(relevant_docs)}/{len(docs)} relevant)"],
    }


def generate(state: dict, settings: AppSettings) -> dict:
    """Generate an answer from the relevant documents."""
    llm = get_chat_model(settings)
    question = state.get("rewritten_question") or state["question"]
    docs = state.get("documents", [])

    context = "\n\n---\n\n".join(
        f"[Source: {d.get('metadata', {}).get('source', 'unknown')}]\n{d['text']}"
        for d in docs
    )
    if not context:
        context = "No relevant documents found."

    prompt = _prep_prompt(GENERATOR_PROMPT.format(context=context, question=question), settings)
    response = llm.invoke([HumanMessage(content=prompt)])

    return {
        "generation": _clean_llm_output(response.content),
        "agent_trace": ["generate"],
    }


def check_hallucination(state: dict, settings: AppSettings) -> dict:
    """Check if the generated answer is grounded in source documents."""
    llm = get_chat_model(settings)
    docs = state.get("documents", [])
    answer = state.get("generation", "")

    sources_text = "\n\n".join(d["text"][:500] for d in docs)
    prompt = _prep_prompt(HALLUCINATION_PROMPT.format(sources=sources_text, answer=answer), settings)
    response = llm.invoke([HumanMessage(content=prompt)])
    parsed = _parse_json(response.content)
    grounded = parsed.get("grounded", True)

    return {
        "answer_grounded": grounded,
        "agent_trace": [f"check_hallucination -> {'grounded' if grounded else 'hallucinated'}"],
    }


def rewrite_question(state: dict, settings: AppSettings) -> dict:
    """Rewrite the question for better retrieval."""
    llm = get_chat_model(settings)
    prompt = _prep_prompt(REWRITE_PROMPT.format(question=state["question"]), settings)
    response = llm.invoke([HumanMessage(content=prompt)])
    rewritten = _clean_llm_output(response.content).strip('"')

    return {
        "rewritten_question": rewritten,
        "documents": [],  # clear previous docs for fresh retrieval
        "agent_trace": [f"rewrite_question -> '{rewritten[:80]}'"],
    }

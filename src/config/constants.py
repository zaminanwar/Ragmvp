"""Prompts, weights, and constants used across the system."""

# Collection names
CHROMA_COLLECTION = "documents"

# Retrieval weights for Reciprocal Rank Fusion
RRF_WEIGHTS = {
    "vector": 1.0,
    "graph": 1.0,
    "keyword": 0.8,
}
RRF_K = 60  # RRF constant

# Default top-k for retrieval
DEFAULT_TOP_K = 10

# --- Agent Prompts ---

ROUTER_PROMPT = """You are a query router. Given a user question, classify it into one of these categories:
- "vector": Simple factual questions about a specific detail in one document
- "keyword": Simple keyword-based lookups or exact phrase matches
- "hybrid": Use this for most questions, especially compliance checks, requirements (e.g. "the vehicle shall..."), or anything that may need information from multiple documents

Default to "hybrid" unless the question is clearly simple enough for "vector" or "keyword".

Return ONLY a JSON object: {{"search_mode": "<mode>"}}

Question: {question}"""

GRADER_PROMPT = """You are a relevance grader for a technical compliance system. Given a user question and a retrieved document, determine if the document contains ANY information that could help answer the question.

Be INCLUSIVE: if the question is about a system requirement (e.g. "the vehicle shall..."), mark a document as relevant if it contains specifications, parameters, or design details that relate to ANY aspect of the requirement — even if the connection is indirect. Different subsystem specs (HVAC, electrical, structural, braking, etc.) often all contribute to meeting a single requirement.

Return ONLY a JSON object: {{"relevant": true}} or {{"relevant": false}}

Question: {question}

Document:
{document}"""

GENERATOR_PROMPT = """You are a technical compliance analyst. Given context from multiple specification documents, answer the question thoroughly.
Use ONLY information from the context below.
When the question is a requirement (e.g. "the vehicle shall..."), assess compliance by citing specific evidence from EACH relevant source document.
Always reference which specification documents (by filename) support each point.

Context:
{context}

Question: {question}

Answer:"""

HALLUCINATION_PROMPT = """You are a hallucination checker. Given source documents and a generated answer, determine if the answer is fully grounded in the sources.

Return ONLY a JSON object: {{"grounded": true}} or {{"grounded": false}}

Sources:
{sources}

Answer: {answer}"""

REWRITE_PROMPT = """You are a query rewriter. The original query did not retrieve relevant documents.
Rewrite the query to be more specific or use different terminology that might match the document content better.

Original query: {question}

Return ONLY the rewritten query text, nothing else."""

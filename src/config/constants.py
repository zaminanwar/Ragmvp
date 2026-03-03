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
DEFAULT_TOP_K = 5

# --- Agent Prompts ---

ROUTER_PROMPT = """\
You are a query router. Given a user question, classify it into one of these categories:
- "vector": Factual questions about specific topics in the documents
- "graph": Questions about relationships, entities, or connections between concepts
- "keyword": Simple keyword-based lookups or exact phrase matches
- "hybrid": Complex questions that benefit from multiple retrieval strategies

Return ONLY a JSON object: {{"search_mode": "<mode>"}}

Question: {question}"""

GRADER_PROMPT = """\
You are a relevance grader. Given a user question and a retrieved document, determine if the document is relevant.

Return ONLY a JSON object: {{"relevant": true}} or {{"relevant": false}}

Question: {question}

Document:
{document}"""

GENERATOR_PROMPT = """\
You are a helpful assistant answering questions based on the provided context.
Use ONLY the information from the context below. If the context doesn't contain enough information, say so.
Always cite which source documents support your answer.

Context:
{context}

Question: {question}

Answer:"""

HALLUCINATION_PROMPT = """\
You are a hallucination checker. Given source documents and a generated answer, determine if the answer is fully grounded in the sources.

Return ONLY a JSON object: {{"grounded": true}} or {{"grounded": false}}

Sources:
{sources}

Answer: {answer}"""

REWRITE_PROMPT = """\
You are a query rewriter. The original query did not retrieve relevant documents.
Rewrite the query to be more specific or use different terminology that might match the document content better.

Original query: {question}

Return ONLY the rewritten query text, nothing else."""

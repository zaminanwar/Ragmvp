# Local Agentic GraphRAG

A fully local Agentic RAG system combining **Microsoft GraphRAG** (knowledge graphs), **ChromaDB** (vector search), **BM25** (keyword search), and **LangGraph** (agentic orchestration) — all running locally via **Ollama** with zero cloud API dependencies.

## Architecture

```
User uploads document
  -> Parse (unstructured) -> Chunk (RecursiveCharacterTextSplitter)
  -> [ChromaDB vector indexing] + [GraphRAG knowledge graph indexing]

User asks question
  -> LangGraph Router (classifies query intent)
  -> Hybrid Retriever (vector + graph + keyword, fused via RRF)
  -> Document Grader (filters irrelevant docs; rewrites query if needed)
  -> Generator (synthesizes answer from grounded context)
  -> Hallucination Checker (verifies answer is grounded in sources)
  -> Return answer with citations + agent trace
```

### Agentic Patterns

The LangGraph pipeline implements three state-of-the-art RAG patterns:

- **Adaptive RAG** — Router classifies query intent and routes to optimal retrieval strategy
- **Corrective RAG** — Grades retrieved documents, rewrites query if results are irrelevant (up to 3 retries)
- **Self-Reflective RAG** — Checks generated answers for hallucination, regenerates if not grounded

## Prerequisites

- Python 3.11+
- [Ollama](https://ollama.ai) installed and running

## Quick Start

```bash
# 1. Install dependencies
make install

# 2. Pull required Ollama models
make setup-ollama

# 3. Verify everything is working
make verify

# 4. Launch the UI
make run
```

Then open http://localhost:8501 in your browser.

## Usage

1. **Settings** — Verify Ollama connection and view configuration
2. **Documents** — Upload files (PDF, DOCX, TXT, HTML, MD, CSV). Click "Build Knowledge Graph" to run GraphRAG indexing
3. **Chat** — Ask questions. The agent will route, retrieve, grade, generate, and verify answers automatically
4. **Knowledge Graph** — Interactive visualization of extracted entities and relationships

## Tech Stack

| Component | Technology |
|-----------|-----------|
| LLM | Ollama + llama3.1:8b |
| Embeddings | Ollama + nomic-embed-text |
| Vector DB | ChromaDB |
| Knowledge Graph | Microsoft GraphRAG |
| Agent Framework | LangGraph |
| Keyword Search | BM25 (rank-bm25) |
| Doc Parsing | unstructured |
| UI | Streamlit + Pyvis |

## Project Structure

```
src/
├── config/         # Settings and constants
├── models/         # Ollama model factories
├── ingestion/      # Document parsing, chunking, indexing
├── retrieval/      # Vector, graph, keyword, hybrid retrievers
├── agent/          # LangGraph state machine (nodes, edges, graph)
├── ui/             # Streamlit app and pages
└── utils/          # Text and file utilities
```

## Development

```bash
# Run tests (excluding integration tests)
pytest tests/ -v -m "not integration"

# Run all tests (requires Ollama)
make test

# Run with coverage
make test-cov
```

## Configuration

Copy `.env.example` to `.env` and adjust values:

```bash
cp .env.example .env
```

Key settings:
- `OLLAMA_BASE_URL` — Ollama server URL (default: http://localhost:11434)
- `OLLAMA_CHAT_MODEL` — Chat model (default: llama3.1:8b)
- `OLLAMA_EMBEDDING_MODEL` — Embedding model (default: nomic-embed-text)

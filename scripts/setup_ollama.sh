#!/usr/bin/env bash
set -euo pipefail

echo "=== Setting up Ollama models ==="

if ! command -v ollama &> /dev/null; then
    echo "ERROR: Ollama is not installed. Install from https://ollama.ai"
    exit 1
fi

echo "Pulling llama3.1:8b (chat model)..."
ollama pull llama3.1:8b

echo "Pulling nomic-embed-text (embedding model)..."
ollama pull nomic-embed-text

echo ""
echo "=== Ollama setup complete ==="
ollama list

.PHONY: setup install run index test verify clean

install:
	pip install -e ".[dev]"

setup-ollama:
	bash scripts/setup_ollama.sh

setup: install setup-ollama verify

verify:
	python scripts/verify_setup.py

run:
	streamlit run src/ui/app.py --server.port 8501

index:
	python -c "from src.ingestion.pipeline import IngestionPipeline; from src.config.settings import AppSettings; p = IngestionPipeline(AppSettings()); import asyncio; asyncio.run(p.trigger_graph_indexing())"

test:
	pytest tests/ -v --tb=short

test-cov:
	pytest tests/ -v --cov=src --cov-report=term-missing

clean:
	rm -rf data/chroma_db/* data/graphrag_output/* data/graphrag_cache/* data/graphrag_reports/*

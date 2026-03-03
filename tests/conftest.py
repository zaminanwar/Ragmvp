"""Shared test fixtures."""

import tempfile
from pathlib import Path

import pytest

from src.config.settings import AppSettings


@pytest.fixture
def tmp_data_dir(tmp_path):
    """Create temporary data directories."""
    (tmp_path / "chroma_db").mkdir()
    (tmp_path / "input").mkdir()
    (tmp_path / "graphrag_output").mkdir()
    return tmp_path


@pytest.fixture
def test_settings(tmp_data_dir):
    """App settings pointing to temp directories."""
    return AppSettings(
        chroma={"persist_directory": str(tmp_data_dir / "chroma_db")},
        graphrag={
            "input_dir": str(tmp_data_dir / "input"),
            "output_dir": str(tmp_data_dir / "graphrag_output"),
        },
        data_dir=tmp_data_dir,
    )


@pytest.fixture
def sample_text():
    """Sample document text for testing."""
    return (
        "Artificial intelligence (AI) is intelligence demonstrated by machines. "
        "Machine learning is a subset of AI that enables systems to learn from data. "
        "Deep learning is a subset of machine learning using neural networks with many layers. "
        "Natural language processing (NLP) is a field of AI focused on human language understanding. "
        "Large language models (LLMs) like GPT and LLaMA are trained on vast text corpora. "
        "Retrieval-Augmented Generation (RAG) combines retrieval with generation for grounded answers."
    )


@pytest.fixture
def sample_chunks():
    """Pre-made chunks for testing."""
    return [
        {
            "id": "chunk_001",
            "text": "Artificial intelligence (AI) is intelligence demonstrated by machines.",
            "metadata": {"source": "test.txt", "chunk_index": 0},
        },
        {
            "id": "chunk_002",
            "text": "Machine learning is a subset of AI that enables systems to learn from data.",
            "metadata": {"source": "test.txt", "chunk_index": 1},
        },
        {
            "id": "chunk_003",
            "text": "RAG combines retrieval with generation for grounded answers.",
            "metadata": {"source": "test.txt", "chunk_index": 2},
        },
    ]

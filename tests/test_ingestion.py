"""Tests for the ingestion pipeline components."""

import pytest

from src.ingestion.chunker import create_chunks
from src.config.settings import IngestionSettings


class TestChunker:
    def test_create_chunks_returns_list(self, sample_text):
        chunks = create_chunks(sample_text)
        assert isinstance(chunks, list)
        assert len(chunks) > 0

    def test_chunks_have_required_keys(self, sample_text):
        chunks = create_chunks(sample_text)
        for chunk in chunks:
            assert "id" in chunk
            assert "text" in chunk
            assert "metadata" in chunk

    def test_chunk_ids_are_unique(self, sample_text):
        chunks = create_chunks(sample_text)
        ids = [c["id"] for c in chunks]
        assert len(ids) == len(set(ids))

    def test_metadata_propagated(self, sample_text):
        chunks = create_chunks(sample_text, metadata={"source": "test.pdf"})
        for chunk in chunks:
            assert chunk["metadata"]["source"] == "test.pdf"

    def test_custom_settings(self, sample_text):
        settings = IngestionSettings(chunk_size=100, chunk_overlap=10)
        chunks = create_chunks(sample_text, settings=settings)
        assert len(chunks) > 0
        for chunk in chunks:
            assert len(chunk["text"]) <= 200  # allow some flexibility

    def test_empty_text(self):
        chunks = create_chunks("")
        assert isinstance(chunks, list)


class TestParser:
    def test_parse_txt_file(self, tmp_path):
        txt_file = tmp_path / "test.txt"
        txt_file.write_text("Hello world. This is a test document.")

        from src.ingestion.parser import parse_document
        text = parse_document(txt_file)
        assert "Hello world" in text

    def test_parse_nonexistent_file(self):
        from src.ingestion.parser import parse_document
        with pytest.raises(FileNotFoundError):
            parse_document("/nonexistent/file.txt")

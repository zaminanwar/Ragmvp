"""Ingestion pipeline orchestrator: parse -> chunk -> dual index."""

from pathlib import Path

from src.config.settings import AppSettings
from src.ingestion.chunker import create_chunks
from src.ingestion.graph_indexer import GraphIndexer
from src.ingestion.parser import parse_document, parse_uploaded_bytes
from src.ingestion.vector_indexer import VectorIndexer


class IngestionPipeline:
    """Orchestrates document ingestion into ChromaDB and GraphRAG."""

    def __init__(self, settings: AppSettings):
        self.settings = settings
        self.vector_indexer = VectorIndexer(settings)
        self.graph_indexer = GraphIndexer(settings)

    def ingest_file(self, file_path: str | Path) -> dict:
        """Ingest a file from disk: parse, chunk, index to ChromaDB, stage for GraphRAG."""
        file_path = Path(file_path)
        text = parse_document(file_path)
        return self._process_text(text, file_path.name)

    def ingest_uploaded(self, content: bytes, filename: str) -> dict:
        """Ingest an uploaded file: parse bytes, chunk, index to ChromaDB, stage for GraphRAG."""
        text = parse_uploaded_bytes(content, filename)
        return self._process_text(text, filename)

    def _process_text(self, text: str, filename: str) -> dict:
        """Process extracted text: chunk, vector-index, and stage for graph."""
        metadata = {"source": filename}
        chunks = create_chunks(text, self.settings.ingestion, metadata)
        indexed_count = self.vector_indexer.index_chunks(chunks)
        self.graph_indexer.add_document_for_indexing(text, filename)

        return {
            "filename": filename,
            "text_length": len(text),
            "chunk_count": len(chunks),
            "indexed_count": indexed_count,
        }

    async def trigger_graph_indexing(self) -> bool:
        """Trigger a full GraphRAG indexing run."""
        return await self.graph_indexer.build_index()

    def get_stats(self) -> dict:
        """Return ingestion statistics."""
        return {
            "chroma_count": self.vector_indexer.get_count(),
            "graphrag_input_count": self.graph_indexer.get_input_document_count(),
            "graphrag_index_exists": self.graph_indexer.has_index(),
        }

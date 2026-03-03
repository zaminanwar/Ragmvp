"""GraphRAG knowledge graph indexing."""

import asyncio
import shutil
from pathlib import Path

from src.config.settings import AppSettings
from src.utils.file_utils import ensure_dir


class GraphIndexer:
    """Manages GraphRAG indexing pipeline."""

    def __init__(self, settings: AppSettings):
        self.settings = settings
        self.input_dir = Path(settings.graphrag.input_dir)
        self.output_dir = Path(settings.graphrag.output_dir)
        self.project_dir = Path(settings.graphrag.project_dir)
        ensure_dir(self.input_dir)
        ensure_dir(self.output_dir)

    def add_document_for_indexing(self, text: str, filename: str):
        """Write a document's text to the GraphRAG input directory."""
        safe_name = Path(filename).stem + ".txt"
        output_path = self.input_dir / safe_name
        output_path.write_text(text, encoding="utf-8")

    def get_input_document_count(self) -> int:
        """Count documents in the input directory."""
        return len(list(self.input_dir.glob("*.txt")))

    async def build_index(self) -> bool:
        """Run the GraphRAG indexing pipeline.

        This is a long-running operation that extracts entities,
        relationships, and builds community reports.
        """
        try:
            from graphrag.api import build_index
            from graphrag.config import load_config

            config = load_config(self.project_dir)
            await build_index(config=config)
            return True
        except Exception as e:
            print(f"GraphRAG indexing failed: {e}")
            return False

    def has_index(self) -> bool:
        """Check if GraphRAG output exists."""
        entities_path = self.output_dir / "entities.parquet"
        return entities_path.exists()

    def clear_index(self):
        """Remove all GraphRAG output."""
        if self.output_dir.exists():
            for item in self.output_dir.iterdir():
                if item.is_dir():
                    shutil.rmtree(item)
                else:
                    item.unlink()

"""GraphRAG retriever using local and global search."""

import asyncio
from pathlib import Path

from src.config.settings import AppSettings


class GraphRetriever:
    """Retrieves answers from GraphRAG's knowledge graph."""

    def __init__(self, settings: AppSettings):
        self.settings = settings
        self.project_dir = Path(settings.graphrag.project_dir)
        self.output_dir = Path(settings.graphrag.output_dir)
        self.community_level = settings.graphrag.community_level

    def _has_index(self) -> bool:
        """Check if GraphRAG index exists."""
        return (self.output_dir / "entities.parquet").exists()

    async def _local_search(self, query: str) -> str:
        """Run GraphRAG local search (entity-focused)."""
        from graphrag.api import local_search
        from graphrag.config import load_config

        config = load_config(self.project_dir)
        result = await local_search(
            config=config,
            community_level=self.community_level,
            query=query,
        )
        if isinstance(result, tuple):
            return str(result[0])
        return str(result)

    async def _global_search(self, query: str) -> str:
        """Run GraphRAG global search (community-level summaries)."""
        from graphrag.api import global_search
        from graphrag.config import load_config

        config = load_config(self.project_dir)
        result = await global_search(
            config=config,
            community_level=self.community_level,
            query=query,
        )
        if isinstance(result, tuple):
            return str(result[0])
        return str(result)

    def retrieve(self, query: str, mode: str = "local") -> list[dict]:
        """Retrieve from GraphRAG. Returns a list with one result document."""
        if not self._has_index():
            return []

        try:
            if mode == "global":
                result_text = asyncio.run(self._global_search(query))
            else:
                result_text = asyncio.run(self._local_search(query))

            if result_text and result_text.strip():
                return [{
                    "text": result_text,
                    "metadata": {"search_mode": mode},
                    "score": 1.0,
                    "source": "graph",
                }]
        except Exception as e:
            print(f"GraphRAG retrieval error: {e}")

        return []

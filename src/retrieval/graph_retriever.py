"""GraphRAG retriever using local and global search."""

from pathlib import Path

import pandas as pd

from src.config.settings import AppSettings
from src.utils.async_utils import run_async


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

    def _load_parquet(self, name: str) -> pd.DataFrame:
        """Load a parquet file from the output directory."""
        path = self.output_dir / f"{name}.parquet"
        if path.exists():
            return pd.read_parquet(path)
        return pd.DataFrame()

    async def _local_search(self, query: str) -> str:
        """Run GraphRAG local search (entity-focused)."""
        from graphrag.api import local_search
        from graphrag.config.load_config import load_config

        config = load_config(root_dir=self.project_dir)

        entities = self._load_parquet("entities")
        communities = self._load_parquet("communities")
        community_reports = self._load_parquet("community_reports")
        text_units = self._load_parquet("text_units")
        relationships = self._load_parquet("relationships")
        covariates_path = self.output_dir / "covariates.parquet"
        covariates = pd.read_parquet(covariates_path) if covariates_path.exists() else None

        result = await local_search(
            config=config,
            entities=entities,
            communities=communities,
            community_reports=community_reports,
            text_units=text_units,
            relationships=relationships,
            covariates=covariates,
            community_level=self.community_level,
            response_type="Multiple Paragraphs",
            query=query,
        )
        if isinstance(result, tuple):
            return str(result[0])
        return str(result)

    async def _global_search(self, query: str) -> str:
        """Run GraphRAG global search (community-level summaries)."""
        from graphrag.api import global_search
        from graphrag.config.load_config import load_config

        config = load_config(root_dir=self.project_dir)

        entities = self._load_parquet("entities")
        communities = self._load_parquet("communities")
        community_reports = self._load_parquet("community_reports")

        result = await global_search(
            config=config,
            entities=entities,
            communities=communities,
            community_reports=community_reports,
            community_level=self.community_level,
            dynamic_community_selection=False,
            response_type="Multiple Paragraphs",
            query=query,
        )
        if isinstance(result, tuple):
            return str(result[0])
        return str(result)

    def retrieve(self, query: str, mode: str = "global") -> list[dict]:
        """Retrieve from GraphRAG. Returns a list with one result document.

        Defaults to global search (community reports) which doesn't require
        LanceDB entity embeddings. Falls back to the other mode on error.
        """
        if not self._has_index():
            return []

        for search_mode in ([mode, "local"] if mode == "global" else [mode, "global"]):
            try:
                if search_mode == "global":
                    result_text = run_async(self._global_search(query))
                else:
                    result_text = run_async(self._local_search(query))

                if result_text and result_text.strip():
                    return [{
                        "text": result_text,
                        "metadata": {
                            "source": "GraphRAG Knowledge Graph (cross-document synthesis)",
                            "search_mode": search_mode,
                        },
                        "score": 1.0,
                        "source": "graph",
                    }]
            except Exception as e:
                print(f"GraphRAG {search_mode} search error: {e}")
                continue

        return []

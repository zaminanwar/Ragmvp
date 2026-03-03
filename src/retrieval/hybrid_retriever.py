"""Hybrid retriever combining vector, graph, and keyword search via Reciprocal Rank Fusion."""

from src.config.constants import DEFAULT_TOP_K, RRF_K, RRF_WEIGHTS
from src.config.settings import AppSettings
from src.retrieval.graph_retriever import GraphRetriever
from src.retrieval.keyword_retriever import KeywordRetriever
from src.retrieval.vector_retriever import VectorRetriever


class HybridRetriever:
    """Combines multiple retrieval methods using Reciprocal Rank Fusion."""

    def __init__(self, settings: AppSettings):
        self.settings = settings
        self.vector_retriever = VectorRetriever(settings)
        self.graph_retriever = GraphRetriever(settings)
        self.keyword_retriever = KeywordRetriever(settings)

    def retrieve(
        self,
        query: str,
        mode: str = "hybrid",
        top_k: int = DEFAULT_TOP_K,
    ) -> list[dict]:
        """Retrieve documents using the specified mode.

        Modes: vector, graph, keyword, hybrid
        """
        if mode == "vector":
            return self.vector_retriever.retrieve(query, top_k)
        elif mode == "graph":
            return self.graph_retriever.retrieve(query)
        elif mode == "keyword":
            return self.keyword_retriever.retrieve(query, top_k)
        else:
            return self._hybrid_retrieve(query, top_k)

    def _hybrid_retrieve(self, query: str, top_k: int) -> list[dict]:
        """Combine results from all retrievers using RRF."""
        vector_docs = self.vector_retriever.retrieve(query, top_k)
        graph_docs = self.graph_retriever.retrieve(query)
        keyword_docs = self.keyword_retriever.retrieve(query, top_k)

        return self._reciprocal_rank_fusion(
            {"vector": vector_docs, "graph": graph_docs, "keyword": keyword_docs},
            top_k,
        )

    def _reciprocal_rank_fusion(
        self,
        results: dict[str, list[dict]],
        top_k: int,
    ) -> list[dict]:
        """Merge ranked lists using RRF with source diversity.

        Ensures results include chunks from as many different source documents
        as possible, not just the highest-scoring chunks (which may cluster
        from a single document).
        """
        doc_scores: dict[str, float] = {}
        doc_map: dict[str, dict] = {}

        for source, docs in results.items():
            weight = RRF_WEIGHTS.get(source, 1.0)
            for rank, doc in enumerate(docs):
                key = doc["text"][:200]  # dedup key
                rrf_score = weight / (RRF_K + rank + 1)
                doc_scores[key] = doc_scores.get(key, 0) + rrf_score
                if key not in doc_map:
                    doc_map[key] = doc

        sorted_keys = sorted(doc_scores, key=lambda k: doc_scores[k], reverse=True)

        # Source-diversity selection: pick the best chunk from each source
        # document first, then fill remaining slots by score
        fused = []
        seen_sources: set[str] = set()
        used_keys: set[str] = set()

        # First pass: best chunk per source document
        for key in sorted_keys:
            doc = doc_map[key]
            src_file = doc.get("metadata", {}).get("source", "unknown")
            if src_file not in seen_sources:
                seen_sources.add(src_file)
                used_keys.add(key)
                entry = doc.copy()
                entry["rrf_score"] = doc_scores[key]
                entry["source"] = "hybrid"
                fused.append(entry)
                if len(fused) >= top_k:
                    break

        # Second pass: fill remaining slots by score
        for key in sorted_keys:
            if len(fused) >= top_k:
                break
            if key in used_keys:
                continue
            used_keys.add(key)
            doc = doc_map[key].copy()
            doc["rrf_score"] = doc_scores[key]
            doc["source"] = "hybrid"
            fused.append(doc)

        return fused

"""Tests for retrieval components."""

import pytest

from src.retrieval.hybrid_retriever import HybridRetriever


class TestRRF:
    def test_rrf_fusion_deduplicates(self):
        """Test that RRF properly fuses and deduplicates results."""
        from src.config.settings import AppSettings

        # Test the RRF fusion logic directly
        retriever = HybridRetriever.__new__(HybridRetriever)

        results = {
            "vector": [
                {"text": "doc A about AI", "metadata": {}, "score": 0.9, "source": "vector"},
                {"text": "doc B about ML", "metadata": {}, "score": 0.8, "source": "vector"},
            ],
            "keyword": [
                {"text": "doc A about AI", "metadata": {}, "score": 5.0, "source": "keyword"},
                {"text": "doc C about NLP", "metadata": {}, "score": 3.0, "source": "keyword"},
            ],
            "graph": [],
        }

        fused = retriever._reciprocal_rank_fusion(results, top_k=5)
        assert len(fused) == 3  # A, B, C (A deduplicated)
        # doc A should rank highest since it appears in both lists
        assert "doc A" in fused[0]["text"]

    def test_rrf_empty_results(self):
        retriever = HybridRetriever.__new__(HybridRetriever)
        fused = retriever._reciprocal_rank_fusion(
            {"vector": [], "graph": [], "keyword": []}, top_k=5
        )
        assert fused == []


class TestKeywordRetriever:
    def test_bm25_empty_corpus(self, test_settings):
        from src.retrieval.keyword_retriever import KeywordRetriever

        retriever = KeywordRetriever(test_settings)
        results = retriever.retrieve("test query")
        assert results == []

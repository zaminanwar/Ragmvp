"""Integration tests (require Ollama to be running)."""

import pytest


@pytest.mark.integration
class TestOllamaIntegration:
    @pytest.mark.asyncio
    async def test_ollama_health(self):
        from src.models.ollama_models import check_ollama_health

        health = await check_ollama_health()
        assert health["status"] == "ok"

    @pytest.mark.asyncio
    async def test_chat_model_responds(self):
        from src.config.settings import OllamaSettings
        from src.models.ollama_models import get_chat_model
        from langchain_core.messages import HumanMessage

        settings = OllamaSettings()
        llm = get_chat_model(settings)
        response = llm.invoke([HumanMessage(content="Say hello in one word.")])
        assert len(response.content) > 0

    @pytest.mark.asyncio
    async def test_embedding_model_embeds(self):
        from src.config.settings import OllamaSettings
        from src.models.ollama_models import get_embedding_model

        settings = OllamaSettings()
        embeddings = get_embedding_model(settings)
        result = embeddings.embed_query("test text")
        assert isinstance(result, list)
        assert len(result) > 0


@pytest.mark.integration
class TestIngestionIntegration:
    def test_full_ingest_and_retrieve(self, test_settings, sample_text, tmp_path):
        """End-to-end: ingest text -> retrieve from ChromaDB."""
        txt_file = tmp_path / "test_doc.txt"
        txt_file.write_text(sample_text)

        from src.ingestion.pipeline import IngestionPipeline

        pipeline = IngestionPipeline(test_settings)
        result = pipeline.ingest_file(txt_file)
        assert result["chunk_count"] > 0
        assert result["indexed_count"] > 0

        from src.retrieval.vector_retriever import VectorRetriever

        retriever = VectorRetriever(test_settings)
        docs = retriever.retrieve("What is artificial intelligence?", top_k=3)
        assert len(docs) > 0
        assert any("intelligence" in d["text"].lower() for d in docs)

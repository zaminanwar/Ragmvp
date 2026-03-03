"""ChromaDB vector similarity retriever."""

from langchain_ollama import OllamaEmbeddings

from src.config.settings import AppSettings
from src.ingestion.vector_indexer import VectorIndexer


class VectorRetriever:
    """Retrieves documents from ChromaDB by cosine similarity."""

    def __init__(self, settings: AppSettings):
        self.settings = settings
        self.indexer = VectorIndexer(settings)
        self.embedding_model = OllamaEmbeddings(
            base_url=settings.ollama.base_url,
            model=settings.ollama.embedding_model,
        )

    def retrieve(self, query: str, top_k: int = 5) -> list[dict]:
        """Retrieve top_k most similar documents for query."""
        query_embedding = self.embedding_model.embed_query(query)

        results = self.indexer.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        docs = []
        if results["documents"] and results["documents"][0]:
            for i, doc_text in enumerate(results["documents"][0]):
                docs.append({
                    "text": doc_text,
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "score": 1 - results["distances"][0][i],  # cosine distance -> similarity
                    "source": "vector",
                })
        return docs

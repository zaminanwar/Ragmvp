"""ChromaDB vector indexing."""

import chromadb
from langchain_ollama import OllamaEmbeddings

from src.config.settings import AppSettings


class VectorIndexer:
    """Manages ChromaDB collection for document chunks."""

    def __init__(self, settings: AppSettings):
        self.settings = settings
        self.client = chromadb.PersistentClient(path=settings.chroma.persist_directory)
        self.embedding_model = OllamaEmbeddings(
            base_url=settings.ollama.base_url,
            model=settings.ollama.embedding_model,
        )
        self.collection = self.client.get_or_create_collection(
            name=settings.chroma.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def index_chunks(self, chunks: list[dict]) -> int:
        """Add chunks to ChromaDB. Returns count of added chunks."""
        if not chunks:
            return 0

        texts = [c["text"] for c in chunks]
        embeddings = self.embedding_model.embed_documents(texts)

        ids = [c["id"] for c in chunks]
        metadatas = [c["metadata"] for c in chunks]

        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )
        return len(chunks)

    def get_count(self) -> int:
        """Return the number of documents in the collection."""
        return self.collection.count()

    def get_all_documents(self) -> dict:
        """Return all documents in the collection."""
        return self.collection.get(include=["documents", "metadatas"])

    def delete_collection(self):
        """Delete the entire collection."""
        self.client.delete_collection(self.settings.chroma.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.settings.chroma.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

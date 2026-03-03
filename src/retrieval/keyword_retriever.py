"""BM25 keyword retriever backed by ChromaDB document store."""

from rank_bm25 import BM25Okapi

from src.config.settings import AppSettings
from src.ingestion.vector_indexer import VectorIndexer


class KeywordRetriever:
    """BM25 keyword search over documents stored in ChromaDB."""

    def __init__(self, settings: AppSettings):
        self.settings = settings
        self.indexer = VectorIndexer(settings)
        self._bm25 = None
        self._corpus_docs = None
        self._corpus_ids = None

    def _build_index(self):
        """Build BM25 index from all documents in ChromaDB."""
        all_docs = self.indexer.get_all_documents()
        if not all_docs["documents"]:
            self._bm25 = None
            self._corpus_docs = []
            self._corpus_ids = []
            return

        self._corpus_docs = all_docs["documents"]
        self._corpus_ids = all_docs["ids"]
        self._corpus_metadatas = all_docs.get("metadatas", [{}] * len(self._corpus_docs))

        tokenized = [doc.lower().split() for doc in self._corpus_docs]
        self._bm25 = BM25Okapi(tokenized)

    def retrieve(self, query: str, top_k: int = 5) -> list[dict]:
        """Retrieve top_k documents by BM25 score."""
        self._build_index()

        if not self._bm25 or not self._corpus_docs:
            return []

        tokenized_query = query.lower().split()
        scores = self._bm25.get_scores(tokenized_query)

        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

        docs = []
        for idx in ranked_indices:
            if scores[idx] > 0:
                docs.append({
                    "text": self._corpus_docs[idx],
                    "metadata": self._corpus_metadatas[idx] if idx < len(self._corpus_metadatas) else {},
                    "score": float(scores[idx]),
                    "source": "keyword",
                })
        return docs

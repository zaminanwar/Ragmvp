"""Text chunking using LangChain's RecursiveCharacterTextSplitter."""

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config.settings import IngestionSettings


def create_chunks(
    text: str,
    settings: IngestionSettings | None = None,
    metadata: dict | None = None,
) -> list[dict]:
    """Split text into chunks with metadata.

    Returns a list of dicts with 'text', 'metadata', and 'id' keys.
    """
    if settings is None:
        settings = IngestionSettings()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    docs = splitter.create_documents(
        texts=[text],
        metadatas=[metadata or {}],
    )

    import hashlib

    chunks = []
    for i, doc in enumerate(docs):
        chunk_text = doc.page_content
        chunk_id = hashlib.sha256(f"{chunk_text[:100]}_{i}".encode()).hexdigest()[:16]
        chunk_meta = {**doc.metadata, "chunk_index": i}
        chunks.append({"id": chunk_id, "text": chunk_text, "metadata": chunk_meta})

    return chunks

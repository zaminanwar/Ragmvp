"""Document parsing using the unstructured library."""

from pathlib import Path

from src.utils.text_utils import clean_text


def parse_document(file_path: str | Path) -> str:
    """Parse a document file and return extracted text.

    Supports PDF, DOCX, HTML, TXT, MD, CSV via unstructured.
    """
    from unstructured.partition.auto import partition

    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    elements = partition(filename=str(file_path))
    raw_text = "\n\n".join(str(el) for el in elements if str(el).strip())
    return clean_text(raw_text)


def parse_uploaded_bytes(content: bytes, filename: str) -> str:
    """Parse uploaded file bytes (for Streamlit file_uploader)."""
    import tempfile

    suffix = Path(filename).suffix
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(content)
        tmp.flush()
        return parse_document(tmp.name)

"""Document parsing with fallback for plain text formats."""

from pathlib import Path

from src.utils.text_utils import clean_text

# Plain text extensions that don't need the unstructured library
_PLAIN_TEXT_EXTENSIONS = {".txt", ".md", ".csv"}


def _parse_plain_text(file_path: Path) -> str:
    """Read plain text files directly."""
    return file_path.read_text(encoding="utf-8", errors="replace")


def _parse_with_unstructured(file_path: Path) -> str:
    """Parse documents using the unstructured library."""
    from unstructured.partition.auto import partition

    elements = partition(filename=str(file_path))
    return "\n\n".join(str(el) for el in elements if str(el).strip())


def parse_document(file_path: str | Path) -> str:
    """Parse a document file and return extracted text.

    Uses direct reading for txt/md/csv, falls back to unstructured for others.
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    ext = file_path.suffix.lower()

    if ext in _PLAIN_TEXT_EXTENSIONS:
        raw_text = _parse_plain_text(file_path)
    else:
        try:
            raw_text = _parse_with_unstructured(file_path)
        except ImportError:
            # Fallback: try reading as text anyway
            raw_text = _parse_plain_text(file_path)

    return clean_text(raw_text)


def parse_uploaded_bytes(content: bytes, filename: str) -> str:
    """Parse uploaded file bytes (for Streamlit file_uploader)."""
    import tempfile

    suffix = Path(filename).suffix

    # For plain text formats, decode directly without temp file
    if suffix.lower() in _PLAIN_TEXT_EXTENSIONS:
        raw_text = content.decode("utf-8", errors="replace")
        return clean_text(raw_text)

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(content)
        tmp.flush()
        return parse_document(tmp.name)

"""PDF text extraction and chunking utilities for the RAG feature."""

from __future__ import annotations

import io
import re
from typing import List

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover - pypdf is a declared dependency
    PdfReader = None  # type: ignore[assignment]


class PdfExtractionError(Exception):
    """Raised when a PDF cannot be read or contains no extractable text."""


# Maximum pages to extract from a single PDF (prevents OOM on large docs).
MAX_PDF_PAGES = 40

# Maximum PDF file size in bytes (conservative for low-memory hosts).
MAX_PDF_SIZE = 5 * 1024 * 1024


def is_pdf_file(filename: str, content_type: str | None = None, data: bytes = b"") -> bool:
    """Return True if the supplied file looks like a PDF.

    Checks the filename extension, an optional MIME type, and the PDF magic
    bytes (``%PDF-``) so that renamed non-PDF files are rejected.
    """
    if not filename or not filename.lower().endswith(".pdf"):
        return False
    if content_type and content_type != "application/pdf" and "pdf" not in content_type.lower():
        if not content_type.lower().startswith("application"):
            return False
    if data and not data.lstrip()[:5].startswith(b"%PDF-"):
        return False
    return True


def extract_text_from_pdf(file_bytes: bytes, max_pages: int = MAX_PDF_PAGES) -> str:
    """Extract text from a PDF's bytes.

    Only the first ``max_pages`` pages are extracted so very large PDFs do
    not exhaust memory.

    Raises:
        PdfExtractionError: If the PDF is unreadable, encrypted, has too many
            pages, or contains no extractable text.
    """
    if PdfReader is None:
        raise PdfExtractionError("PDF extraction library (pypdf) is not installed.")

    try:
        reader = PdfReader(io.BytesIO(file_bytes))
    except Exception as exc:
        raise PdfExtractionError(f"Could not open PDF: {exc}") from exc

    if getattr(reader, "is_encrypted", False):
        raise PdfExtractionError("The PDF is encrypted and cannot be read.")

    total_pages = len(reader.pages)
    if total_pages > max_pages:
        raise PdfExtractionError(
            f"The PDF has {total_pages} pages but only the first "
            f"{max_pages} can be processed. Please upload a shorter document."
        )

    pages: List[str] = []
    for page in reader.pages:
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        if text and text.strip():
            pages.append(text.strip())

    full_text = "\n".join(pages).strip()
    if not full_text:
        raise PdfExtractionError(
            "No text could be extracted from this PDF. It may be a scanned image."
        )
    return full_text


def _split_sentences(text: str) -> List[str]:
    """Split text into sentence-like segments."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def chunk_text(
    text: str,
    chunk_size: int = 500,
    overlap: int = 50,
) -> List[str]:
    """Split text into overlapping chunks of roughly ``chunk_size`` characters.

    Sentences are grouped so chunks do not cut mid-sentence where possible,
    with a small amount of overlap between consecutive chunks.
    """
    if not text or not text.strip():
        return []

    sentences = _split_sentences(text)
    if not sentences:
        return [text[:chunk_size]]

    chunks: List[str] = []
    current: List[str] = []
    current_len = 0

    for sentence in sentences:
        sentence_len = len(sentence)

        if sentence_len > chunk_size:
            if current:
                chunks.append(" ".join(current))
                current = []
                current_len = 0
            start = 0
            while start < len(sentence):
                end = start + chunk_size
                chunks.append(sentence[start:end])
                start = end
            continue

        if current and current_len + sentence_len + 1 > chunk_size:
            chunks.append(" ".join(current))
            if overlap > 0 and current:
                current = [current[-1]]
                current_len = len(current[0])
            else:
                current = []
                current_len = 0
            if current and current[0] == sentence:
                current = []
                current_len = 0

        current.append(sentence)
        current_len += sentence_len + 1

    if current:
        chunks.append(" ".join(current))

    cleaned: List[str] = []
    for c in chunks:
        c = c.strip()
        if c and (not cleaned or cleaned[-1] != c):
            cleaned.append(c)
    return cleaned

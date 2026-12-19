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


def is_pdf_file(filename: str, content_type: str | None = None, data: bytes = b"") -> bool:
    """Return True if the supplied file looks like a PDF.

    Checks the filename extension, an optional MIME type, and the PDF magic
    bytes (``%PDF-``) so that renamed non-PDF files are rejected.
    """
    if not filename or not filename.lower().endswith(".pdf"):
        return False
    if content_type and content_type != "application/pdf" and "pdf" not in content_type.lower():
        # Be lenient about the MIME type but reject clearly non-PDF types.
        if not content_type.lower().startswith("application"):
            return False
    if data and not data.lstrip()[:5].startswith(b"%PDF-"):
        return False
    return True


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract text from a PDF's bytes.

    Raises:
        PdfExtractionError: If the PDF is unreadable or contains no text.
    """
    if PdfReader is None:
        raise PdfExtractionError("PDF extraction library (pypdf) is not installed.")

    try:
        reader = PdfReader(io.BytesIO(file_bytes))
    except Exception as exc:
        raise PdfExtractionError(f"Could not open PDF: {exc}") from exc

    if getattr(reader, "is_encrypted", False):
        raise PdfExtractionError("The PDF is encrypted and cannot be read.")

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
    # Normalise common whitespace before splitting.
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    # Split on sentence terminators followed by a space/end, keeping the terminator.
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def chunk_text(
    text: str,
    chunk_size: int = 800,
    overlap: int = 100,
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

    for idx, sentence in enumerate(sentences):
        sentence_len = len(sentence)

        # If a single sentence exceeds chunk_size, flush and hard-split it.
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

        # Would adding this sentence exceed the chunk size?
        if current and current_len + sentence_len + 1 > chunk_size:
            chunks.append(" ".join(current))
            # Carry the last sentence as overlap for the next chunk.
            if overlap > 0 and current:
                current = [current[-1]]
                current_len = len(current[0])
            else:
                current = []
                current_len = 0
            # Avoid immediately re-adding the same sentence as overlap.
            if current and current[0] == sentence:
                current = []
                current_len = 0

        current.append(sentence)
        current_len += sentence_len + 1

    if current:
        chunks.append(" ".join(current))

    # Drop empty chunks and de-duplicate consecutive duplicates.
    cleaned: List[str] = []
    for c in chunks:
        c = c.strip()
        if c and (not cleaned or cleaned[-1] != c):
            cleaned.append(c)
    return cleaned

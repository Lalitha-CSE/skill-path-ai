"""Retrieval-Augmented Generation (RAG) for uploaded PDF documents.

This module keeps the RAG pipeline separate from the Flask route logic so it
can be tested independently. It provides:

- ``RagIndex``: stores PDF text chunks plus their embeddings and retrieves the
  most relevant chunks for a question using cosine similarity.
- ``generate_answer``: builds a prompt from retrieved chunks and asks an LLM to
  answer *only* from that context.

The embedding model is loaded once per process (module-level singleton) and
reused across all calls so PyTorch + model weights are not repeatedly loaded
into memory — this prevents out-of-memory crashes on low-memory instances such
as Render's free tier.

The embedding model and the LLM client are injectable so the core retrieval
and prompt logic can be tested without downloading models or calling an API.
"""

from __future__ import annotations

import os
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_LLM_MODEL = "gpt-4o-mini"
DEFAULT_TOP_K = 3

# Bump this whenever DEFAULT_EMBEDDING_MODEL changes so any cached model
# instance and in-memory embeddings built with the old model are discarded
# and regenerated with the new one. Prevents silently mixing embeddings
# from two different models (which would break cosine similarity).
EMBEDDING_MODEL_VERSION = "all-MiniLM-L6-v2-v1"

# Memory safeguards for low-memory Render instances.
MAX_PDF_PAGES = 40          # maximum pages to extract from a PDF
MAX_DOCUMENT_CHARS = 120000 # maximum document characters to index
MAX_CHUNKS = 150            # maximum chunks to embed per document
CHUNK_SIZE = 500            # smaller chunks reduce the embedding matrix size
CHUNK_OVERLAP = 50          # small overlap between chunks


class RagError(Exception):
    """Raised when the RAG pipeline cannot operate correctly."""


# Module-level singleton: the embedding model is loaded once per process.
_embedding_model_instance = None
_embedding_model_version = None


def reset_embedding_model() -> None:
    """Drop the cached embedding model so it reloads on next use.

    Used by tests and by callers that change DEFAULT_EMBEDDING_MODEL at
    runtime so embeddings are regenerated with the new model.
    """
    global _embedding_model_instance, _embedding_model_version
    _embedding_model_instance = None
    _embedding_model_version = None


def _get_embedding_model():
    """Return a cached SentenceTransformer instance, loading it once.

    The model is reloaded whenever EMBEDDING_MODEL_VERSION changes, which
    forces any downstream stored embeddings to be regenerated with the new
    model rather than being reused stale.
    """
    global _embedding_model_instance, _embedding_model_version
    if (
        _embedding_model_instance is None
        or _embedding_model_version != EMBEDDING_MODEL_VERSION
    ):
        from sentence_transformers import SentenceTransformer

        _embedding_model_instance = SentenceTransformer(DEFAULT_EMBEDDING_MODEL)
        _embedding_model_version = EMBEDDING_MODEL_VERSION
    return _embedding_model_instance


def ensure_embedding_model_loaded() -> Dict[str, Any]:
    """Ensure the embedding model is loaded into memory.

    Returns a dict with ``loaded`` (bool) and ``error`` (str | None).
    Calling this before the first PDF upload pre-loads PyTorch + model
    weights so the upload request doesn't have to pay the one-time
    model-download/load cost mid-request.
    """
    try:
        _get_embedding_model()
        return {"loaded": True, "error": None}
    except MemoryError as exc:
        return {
            "loaded": False,
            "error": "Out of memory while loading the embedding model. "
            "Try a paid Render instance (2 GB+ RAM).",
        }
    except ImportError as exc:
        return {
            "loaded": False,
            "error": (
                "The sentence-transformers library is not installed. "
                "Check requirements.txt and redeploy."
            ),
        }
    except Exception as exc:
        return {"loaded": False, "error": f"Failed to load embedding model: {exc}"}


def _default_embedder() -> Callable[[Sequence[str]], np.ndarray]:
    """Return a function that embeds texts using the cached model.

    The model itself is loaded exactly once (the first time this is called)
    and reused thereafter, so we never reload PyTorch + weights per request.
    """

    def embed(texts: Sequence[str]) -> np.ndarray:
        model = _get_embedding_model()
        try:
            # normalize_embeddings=True makes dot product == cosine similarity.
            return model.encode(
                list(texts), normalize_embeddings=True, convert_to_numpy=True
            )
        except MemoryError as exc:
            raise MemoryError(
                "Out of memory while generating embeddings. "
                "Try uploading a smaller PDF."
            ) from exc
        except Exception as exc:
            raise RuntimeError(
                f"Embedding model failed during encoding: {exc}"
            ) from exc

    return embed


def _default_llm() -> Callable[[str], str]:
    """Return a function that asks OpenAI for an answer to a prompt."""

    def call(prompt: str) -> str:
        from openai import OpenAI

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RagError(
                "OPENAI_API_KEY is not set. Configure it in your environment "
                "(or Render dashboard) to use PDF-based RAG answers."
            )

        client = OpenAI(api_key=api_key)
        model = os.environ.get("LLM_MODEL", DEFAULT_LLM_MODEL)
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        content = response.choices[0].message.content
        if not content:
            raise RagError("The language model returned an empty answer.")
        return content

    return call


class RagIndex:
    """In-memory index of PDF chunks with embeddings for semantic retrieval."""

    def __init__(
        self,
        embedder: Optional[Callable[[Sequence[str]], np.ndarray]] = None,
        llm: Optional[Callable[[str], str]] = None,
        top_k: int = DEFAULT_TOP_K,
        similarity_threshold: float = 0.35,
        max_chunks: int = MAX_CHUNKS,
    ) -> None:
        """Initialize the RAG index.

        Args:
            embedder: Callable mapping a list of strings to a numpy array of
                normalized embeddings. Defaults to sentence-transformers.
            llm: Callable mapping a prompt string to a model answer. Defaults
                to OpenAI.
            top_k: Number of chunks to retrieve per question.
            similarity_threshold: Minimum cosine similarity required for a
                chunk to be considered relevant.
            max_chunks: Maximum number of chunks to index per document.
        """
        self._embedder = embedder or _default_embedder()
        self._llm = llm or _default_llm()
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold
        self.max_chunks = max_chunks
        self.chunks: List[str] = []
        self.embeddings: Optional[np.ndarray] = None
        self.document_name: Optional[str] = None

    def clear(self) -> None:
        """Remove all stored chunks and embeddings."""
        self.chunks = []
        self.embeddings = None
        self.document_name = None

    def add_document(
        self, text: str, document_name: str = "", max_chars: int = MAX_DOCUMENT_CHARS
    ) -> int:
        """Add a document's text to the index, returning the chunk count.

        Raises:
            RagError: If the text is empty, too large, or embedding fails.
            MemoryError: If the system runs out of memory while embedding.
        """
        from utils.pdf_utils import chunk_text

        # Bound the document size before chunking/embedding.
        if not text or not text.strip():
            raise RagError("The PDF contains no text to index.")
        if len(text) > max_chars:
            raise RagError(
                f"The PDF is too large to index ({len(text)} characters). "
                f"Please upload a shorter document (max {max_chars} characters)."
            )

        try:
            chunks = chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
        except Exception as exc:
            raise RagError(f"Failed to chunk the document: {exc}") from exc

        if not chunks:
            raise RagError("The PDF contains no text to index.")

        # Cap the number of chunks to keep the embedding matrix small.
        if len(chunks) > self.max_chunks:
            chunks = chunks[: self.max_chunks]

        try:
            embeddings = np.asarray(self._embedder(chunks), dtype=float)
        except MemoryError as exc:
            raise RagError(
                "Out of memory while generating embeddings. "
                "Try uploading a smaller PDF."
            ) from exc
        except Exception as exc:
            raise RagError(f"Failed to generate embeddings: {exc}") from exc

        if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
            raise RagError("Embedding model returned an unexpected shape.")

        self.chunks = chunks
        self.embeddings = embeddings
        self.document_name = document_name or "uploaded document"
        return len(chunks)

    def retrieve(
        self, question: str, top_k: Optional[int] = None
    ) -> List[Tuple[str, float]]:
        """Return the top-k (chunk, similarity) pairs for a question."""
        if self.embeddings is None or not self.chunks:
            return []

        k = top_k or self.top_k
        try:
            query_vec = np.asarray(self._embedder([question]), dtype=float)[0]
        except MemoryError as exc:
            raise RagError(
                "Out of memory while embedding the question. "
                "Try asking a shorter question."
            ) from exc
        except Exception as exc:
            raise RagError(f"Failed to embed the question: {exc}") from exc

        # Embeddings are normalized, so dot product equals cosine similarity.
        similarities = self.embeddings @ query_vec
        order = np.argsort(-similarities)[:k]
        results: List[Tuple[str, float]] = []
        for idx in order:
            results.append((self.chunks[int(idx)], float(similarities[int(idx)])))
        return results

    def answer(
        self, question: str, top_k: Optional[int] = None
    ) -> Dict[str, Any]:
        """Retrieve relevant chunks and generate an LLM answer from them.

        Returns a dict with:
            - match_found: bool
            - answer: str
            - sources: list of {"chunk_index", "similarity"} dicts
            - error: str | None
        """
        if self.embeddings is None or not self.chunks:
            return {
                "match_found": False,
                "answer": (
                    "No uploaded document has been processed yet. Please upload "
                    "a PDF first, or ask a question about the built-in knowledge base."
                ),
                "sources": [],
                "error": None,
            }

        try:
            retrieved = self.retrieve(question, top_k=top_k)
        except RagError as exc:
            return {
                "match_found": False,
                "answer": str(exc),
                "sources": [],
                "error": str(exc),
            }

        # Filter out chunks below the relevance threshold.
        relevant = [
            (text, score)
            for text, score in retrieved
            if score >= self.similarity_threshold
        ]

        if not relevant:
            return {
                "match_found": False,
                "answer": (
                    "The answer was not found in the uploaded document. "
                    "Try rephrasing your question or upload a different PDF."
                ),
                "sources": [],
                "error": None,
            }

        context = "\n\n".join(
            f"[Chunk {i + 1} (relevance {score:.2f})]\n{text}"
            for i, (text, score) in enumerate(relevant)
        )

        prompt = (
            "You are a helpful learning assistant. Answer the student's question "
            "using ONLY the information in the context below. If the answer is not "
            "present in the context, reply exactly: 'The answer was not found in "
            "the uploaded document.'\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {question}\n\nAnswer:"
        )

        try:
            answer_text = self._llm(prompt)
        except Exception as exc:
            return {
                "match_found": True,
                "answer": f"Could not generate an answer: {exc}",
                "sources": [
                    {"chunk_index": i + 1, "similarity": round(score, 4)}
                    for i, (_, score) in enumerate(relevant)
                ],
                "error": str(exc),
            }

        return {
            "match_found": True,
            "answer": answer_text,
            "sources": [
                {"chunk_index": i + 1, "similarity": round(score, 4)}
                for i, (_, score) in enumerate(relevant)
            ],
            "error": None,
        }

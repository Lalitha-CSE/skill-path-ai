"""Retrieval-Augmented Generation (RAG) for uploaded PDF documents.

This module keeps the RAG pipeline separate from the Flask route logic so it
can be tested independently. It provides:

- ``RagIndex``: stores PDF text chunks plus their embeddings and retrieves the
  most relevant chunks for a question using cosine similarity.
- ``generate_answer``: builds a prompt from retrieved chunks and asks an LLM to
  answer *only* from that context.

Embeddings are produced with the OpenAI Embeddings API
(``text-embedding-3-small``) instead of a local SentenceTransformer/PyTorch
model. This removes the large PyTorch dependency and the one-time model
load that caused Render ``WORKER TIMEOUT`` and out-of-memory crashes on the
free tier.

Texts are embedded in bounded batches to control memory and API usage, and
returned vectors are unit-normalized so the dot product equals cosine
similarity (matching the retrieval math below).

The OpenAI client is created once per process (module-level singleton) and
reused across all calls. The embedding model and the LLM client are injectable
so the core retrieval and prompt logic can be tested without calling an API.
"""

from __future__ import annotations

import os
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import openai
    from openai import OpenAI
except ImportError:  # pragma: no cover - openai is a declared dependency
    openai = None  # type: ignore[assignment]
    OpenAI = None  # type: ignore[assignment]


DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_LLM_MODEL = "gpt-4o-mini"
DEFAULT_TOP_K = 3

# Bump this whenever DEFAULT_EMBEDDING_MODEL changes so any cached client
# and stored embeddings are discarded and regenerated with the new model.
# Prevents silently mixing embeddings from two different models (which would
# break cosine similarity).
EMBEDDING_MODEL_VERSION = "text-embedding-3-small-v1"

# Memory safeguards for low-memory Render instances.
MAX_PDF_PAGES = 40          # maximum pages to extract from a PDF
MAX_DOCUMENT_CHARS = 120000 # maximum document characters to index
MAX_CHUNKS = 150            # maximum chunks to embed per document
CHUNK_SIZE = 500            # smaller chunks reduce the embedding matrix size
CHUNK_OVERLAP = 50          # small overlap between chunks

# OpenAI Embeddings API usage controls.
# OpenAI accepts up to 2048 inputs per embeddings request; keep batches much
# smaller to bound memory and API usage per request.
EMBEDDING_BATCH_SIZE = 100


class RagError(Exception):
    """Raised when the RAG pipeline cannot operate correctly."""


# Module-level singleton: the OpenAI client is created once per process.
_openai_client = None
_openai_client_version = None


def reset_embedding_model() -> None:
    """Drop the cached OpenAI client so it is recreated on next use.

    Used by tests and by callers that change DEFAULT_EMBEDDING_MODEL at
    runtime so embeddings are regenerated with the new model.
    """
    global _openai_client, _openai_client_version
    _openai_client = None
    _openai_client_version = None


def _get_openai_client():
    """Return a cached OpenAI client, creating it once from OPENAI_API_KEY.

    No network call is made here; only the client object is constructed.

    Raises:
        RagError: If OPENAI_API_KEY is not set, the openai library is missing,
            or the client cannot be created.
    """
    global _openai_client, _openai_client_version
    if _openai_client is None or _openai_client_version != EMBEDDING_MODEL_VERSION:
        if OpenAI is None:
            raise RagError(
                "The openai library is not installed. "
                "Check requirements.txt and redeploy."
            )
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RagError(
                "OPENAI_API_KEY is not set. Configure it in your environment "
                "(or Render dashboard) to use PDF-based RAG embeddings."
            )
        _openai_client = OpenAI(api_key=api_key)
        _openai_client_version = EMBEDDING_MODEL_VERSION
    return _openai_client


def ensure_embedding_model_loaded() -> Dict[str, Any]:
    """Ensure the OpenAI client can be configured from OPENAI_API_KEY.

    Does not call the OpenAI API, so warmup is free, fast, and makes no real
    network request. Returns a dict with ``loaded`` (bool) and ``error``
    (str | None).
    """
    try:
        _get_openai_client()
        return {"loaded": True, "error": None}
    except RagError as exc:
        return {"loaded": False, "error": str(exc)}
    except Exception as exc:
        return {"loaded": False, "error": f"Failed to configure OpenAI client: {exc}"}


def _default_embedder() -> Callable[[Sequence[str]], np.ndarray]:
    """Return a function that embeds texts using the OpenAI Embeddings API.

    Texts are sent in bounded batches (``EMBEDDING_BATCH_SIZE``) to control
    memory and API usage. Returned vectors are unit-normalized so dot product
    equals cosine similarity, matching the retrieval math in ``RagIndex``.

    Raises:
        RagError: If the OpenAI API key is missing, the API returns an error,
            the rate limit is hit, or a network error occurs.
    """

    def embed(texts: Sequence[str]) -> np.ndarray:
        client = _get_openai_client()
        text_list = [t for t in texts]
        vectors: List[List[float]] = []
        for start in range(0, len(text_list), EMBEDDING_BATCH_SIZE):
            batch = text_list[start:start + EMBEDDING_BATCH_SIZE]
            try:
                response = client.embeddings.create(
                    model=DEFAULT_EMBEDDING_MODEL,
                    input=batch,
                )
            except openai.AuthenticationError as exc:
                raise RagError(
                    "Invalid OpenAI API key. Check OPENAI_API_KEY."
                ) from exc
            except openai.PermissionDeniedError as exc:
                raise RagError(
                    "OpenAI API key lacks permission to create embeddings."
                ) from exc
            except openai.RateLimitError as exc:
                raise RagError(
                    "OpenAI rate limit reached while embedding. "
                    "Please try again shortly."
                ) from exc
            except openai.APIConnectionError as exc:
                raise RagError(
                    "Network error connecting to OpenAI. "
                    "Check your internet connection."
                ) from exc
            except openai.APIStatusError as exc:
                status = getattr(exc, "code", None)
                raise RagError(
                    f"OpenAI API error (HTTP {status}) while embedding: {exc}"
                ) from exc
            except Exception as exc:
                raise RagError(f"Failed to generate embeddings: {exc}") from exc

            for item in sorted(response.data, key=lambda d: getattr(d, "index", 0)):
                vectors.append(item.embedding)

        if not vectors:
            return np.zeros((0, 0), dtype=float)
        embeddings = np.asarray(vectors, dtype=float)
        # Unit-normalize so dot product == cosine similarity.
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return embeddings / norms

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
                normalized embeddings. Defaults to OpenAI Embeddings API.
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

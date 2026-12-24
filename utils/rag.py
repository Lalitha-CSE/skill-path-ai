"""Retrieval-Augmented Generation (RAG) for uploaded PDF documents.

This module keeps the RAG pipeline separate from the Flask route logic so it
can be tested independently. It provides:

- ``RagIndex``: stores PDF text chunks plus their TF-IDF vectors and retrieves
  the most relevant chunks for a question using cosine similarity.
- Extractive question answering: returns the most relevant chunk text(s)
  directly as the answer, with no external model or paid API call.

Embeddings are produced locally with scikit-learn ``TfidfVectorizer`` and
``cosine_similarity``. This removes the OpenAI Embeddings API and the OpenAI
Chat Completions API entirely, so PDF-based Q&A runs completely free with no
API key and no internet access after dependencies are installed.

Texts are vectorized in a single pass to keep memory low on Render's free
tier. Returned vectors are unit-normalized so the dot product equals cosine
similarity (matching the retrieval math below).

The TF-IDF vectorizer is created per document (fit on that document's chunks)
and reused for question retrieval within the same index.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


DEFAULT_TOP_K = 3

# Memory safeguards for low-memory Render instances.
MAX_PDF_PAGES = 40          # maximum pages to extract from a PDF
MAX_DOCUMENT_CHARS = 120000 # maximum document characters to index
MAX_CHUNKS = 150            # maximum chunks to index per document
CHUNK_SIZE = 500            # smaller chunks reduce the vector-matrix size
CHUNK_OVERLAP = 50          # small overlap between chunks


class RagError(Exception):
    """Raised when the RAG pipeline cannot operate correctly."""


def reset_embedding_model() -> None:
    """No-op kept for backward compatibility.

    Previously dropped a cached OpenAI/SentenceTransformer model. With local
    TF-IDF there is no shared model to reset; each ``RagIndex`` builds its own
    vectorizer on :meth:`RagIndex.add_document`.
    """


def ensure_embedding_model_loaded() -> Dict[str, Any]:
    """Always reports success.

    Local TF-IDF requires no pre-loaded model and makes no network call. The
    vectorizer is built on first PDF upload. Kept so the existing
    ``/api/warmup`` endpoint continues to work without changes.
    """
    return {"loaded": True, "error": None}


def _default_embedder() -> Callable[[Sequence[str]], np.ndarray]:
    """Return a function that vectorizes texts with a fresh TF-IDF vectorizer.

    The vectorizer is fit on the first call and reused for subsequent calls
    within the same index. Returned rows are unit-normalized so dot product
    equals cosine similarity.
    """

    vectorizer: Optional[TfidfVectorizer] = None
    fitted: bool = False

    def embed(texts: Sequence[str]) -> np.ndarray:
        nonlocal vectorizer, fitted
        text_list = [t for t in texts]
        if not text_list:
            return np.zeros((0, 0), dtype=float)
        if not fitted or vectorizer is None:
            vectorizer = TfidfVectorizer(stop_words="english")
            matrix = vectorizer.fit_transform(text_list)
            fitted = True
        else:
            matrix = vectorizer.transform(text_list)
        vectors = np.asarray(matrix.toarray(), dtype=float)
        # Unit-normalize so dot product == cosine similarity.
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return vectors / norms

    return embed


def _default_llm(prompt: str) -> str:
    """Extractive answerer: returns the prompt's context unchanged.

    This replaces the OpenAI Chat Completions call. The caller is responsible
    for injecting only the retrieved chunks into ``prompt``; this function
    returns that context verbatim so no paid LLM is ever invoked.
    """
    return prompt


class RagIndex:
    """In-memory index of PDF chunks with TF-IDF vectors for retrieval."""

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
                normalized vectors. Defaults to a local TF-IDF vectorizer.
            llm: Callable mapping a prompt string to an answer. Defaults to an
                extractive answerer that returns the prompt (retrieved context)
                unchanged; no external API is called.
            top_k: Number of chunks to retrieve per question.
            similarity_threshold: Minimum cosine similarity required for a
                chunk to be considered relevant.
            max_chunks: Maximum number of chunks to index per document.
        """
        self._embedder = embedder or _default_embedder()
        self._llm = llm or _default_llm
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold
        self.max_chunks = max_chunks
        self.chunks: List[str] = []
        self.chunk_pages: List[int] = []
        self.embeddings: Optional[np.ndarray] = None
        self.document_name: Optional[str] = None
        self.pages: Optional[List[Dict[str, Any]]] = None

    def clear(self) -> None:
        """Remove all stored chunks and vectors."""
        self.chunks = []
        self.chunk_pages = []
        self.embeddings = None
        self.document_name = None
        self.pages = None

    def add_document(
        self,
        text_or_chunks: Any,
        document_name: str = "",
        max_chars: int = MAX_DOCUMENT_CHARS,
    ) -> int:
        """Add a document's text or page-aware chunks to the index.

        Args:
            text_or_chunks: Either a plain text string (backward compatible,
                all chunks tagged with page 1) or a list of dicts with
                ``{"text": str, "page": int}`` keys (page-aware chunks).
            document_name: Name of the document being indexed.
            max_chars: Maximum document characters to index (only enforced
                when a plain text string is passed).

        Raises:
            RagError: If the text is empty, too large, or vectorization fails.
            MemoryError: If the system runs out of memory while vectorizing.
        """
        from utils.pdf_utils import chunk_text

        # Normalize input into a list of {"text": str, "page": int} dicts.
        if isinstance(text_or_chunks, str):
            # Backward compatibility: plain text, all chunks page 1.
            text = text_or_chunks
            if not text or not text.strip():
                raise RagError("The PDF contains no text to index.")
            if len(text) > max_chars:
                raise RagError(
                    f"The PDF is too large to index ({len(text)} characters). "
                    f"Please upload a shorter document (max {max_chars} characters)."
                )
            try:
                plain_chunks = chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
            except Exception as exc:
                raise RagError(f"Failed to chunk the document: {exc}") from exc
            chunk_data: List[Dict[str, Any]] = [
                {"text": c, "page": 1} for c in plain_chunks
            ]
        else:
            # Page-aware chunks: list of {"text": ..., "page": ...} dicts.
            chunk_data = [
                {"text": c.get("text", ""), "page": int(c.get("page", 1))}
                for c in text_or_chunks
                if c.get("text", "").strip()
            ]
            if not chunk_data:
                raise RagError("The PDF contains no text to index.")

        if not chunk_data:
            raise RagError("The PDF contains no text to index.")

        # Cap the number of chunks to keep the vector matrix small.
        if len(chunk_data) > self.max_chunks:
            chunk_data = chunk_data[: self.max_chunks]

        chunk_texts = [c["text"] for c in chunk_data]
        chunk_pages = [c["page"] for c in chunk_data]

        try:
            embeddings = np.asarray(self._embedder(chunk_texts), dtype=float)
        except MemoryError as exc:
            raise RagError(
                "Out of memory while vectorizing the document. "
                "Try uploading a smaller PDF."
            ) from exc
        except Exception as exc:
            raise RagError(f"Failed to vectorize the document: {exc}") from exc

        if embeddings.ndim != 2 or embeddings.shape[0] != len(chunk_texts):
            raise RagError("Vectorizer returned an unexpected shape.")

        self.chunks = chunk_texts
        self.chunk_pages = chunk_pages
        self.embeddings = embeddings
        self.document_name = document_name or "uploaded document"
        return len(chunk_texts)

    def retrieve(
        self, question: str, top_k: Optional[int] = None
    ) -> List[Tuple[str, float, int]]:
        """Return the top-k (chunk, similarity, page_number) triples for a question."""
        if self.embeddings is None or not self.chunks:
            return []

        k = top_k or self.top_k
        try:
            query_vec = np.asarray(self._embedder([question]), dtype=float)[0]
        except MemoryError as exc:
            raise RagError(
                "Out of memory while vectorizing the question. "
                "Try asking a shorter question."
            ) from exc
        except Exception as exc:
            raise RagError(f"Failed to vectorize the question: {exc}") from exc

        # Vectors are normalized, so dot product equals cosine similarity.
        similarities = self.embeddings @ query_vec
        order = np.argsort(-similarities)[:k]
        results: List[Tuple[str, float, int]] = []
        for idx in order:
            results.append(
                (
                    self.chunks[int(idx)],
                    float(similarities[int(idx)]),
                    self.chunk_pages[int(idx)],
                )
            )
        return results

    def answer(
        self, question: str, top_k: Optional[int] = None
    ) -> Dict[str, Any]:
        """Retrieve relevant chunks and return an extractive answer.

        Returns a dict with:
            - match_found: bool
            - answer: str  (the relevant chunk text, verbatim)
            - sources: list of {"chunk_index", "page", "similarity", "text"} dicts
            - error: str | None

        No external LLM or paid API is called; the answer is drawn directly
        from the uploaded document's most relevant chunks.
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
            (text, score, page)
            for text, score, page in retrieved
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
            f"[Chunk {i + 1} (page {page}, relevance {score:.2f})]\n{text}"
            for i, (text, score, page) in enumerate(relevant)
        )

        try:
            answer_text = self._llm(context)
        except Exception as exc:
            return {
                "match_found": True,
                "answer": f"Could not generate an answer: {exc}",
                "sources": [
                    {
                        "chunk_index": i + 1,
                        "page": page,
                        "similarity": round(score, 4),
                        "text": text,
                    }
                    for i, (text, score, page) in enumerate(relevant)
                ],
                "error": str(exc),
            }

        return {
            "match_found": True,
            "answer": answer_text,
            "sources": [
                {
                    "chunk_index": i + 1,
                    "page": page,
                    "similarity": round(score, 4),
                    "text": text,
                }
                for i, (text, score, page) in enumerate(relevant)
            ],
            "error": None,
        }

    def summarize(
        self, max_points: int = 5
    ) -> Dict[str, Any]:
        """Generate an extractive summary of the indexed PDF document.

        Selects the most important sentences using TF-IDF importance scoring
        (no external model or paid API call). Each summary point is a verbatim
        sentence from the uploaded document, tagged with its source page.

        Args:
            max_points: Maximum number of summary bullet points to return.

        Returns:
            A dict with:
                - match_found: bool
                - summary: str  (bullet-point summary text)
                - points: list of {"text": str, "page": int, "score": float} dicts
                - error: str | None
        """
        if self.embeddings is None or not self.chunks:
            return {
                "match_found": False,
                "summary": "",
                "points": [],
                "error": (
                    "No PDF has been uploaded yet. Please upload a PDF first."
                ),
            }

        from utils.pdf_utils import _split_sentences

        # Collect all sentences with their page numbers.
        sentence_data: List[Dict[str, Any]] = []
        for chunk_index, (chunk_text, page) in enumerate(
            zip(self.chunks, self.chunk_pages)
        ):
            sentences = _split_sentences(chunk_text)
            for sentence in sentences:
                if sentence and len(sentence) > 10:
                    sentence_data.append(
                        {
                            "text": sentence,
                            "page": page,
                            "chunk_index": chunk_index,
                        }
                    )

        if not sentence_data:
            return {
                "match_found": False,
                "summary": "",
                "points": [],
                "error": "No sentences found in the uploaded document.",
            }

        sentence_texts = [s["text"] for s in sentence_data]

        # Fit TF-IDF on sentences to score importance.
        sentence_vectorizer = TfidfVectorizer(stop_words="english")
        try:
            sentence_matrix = sentence_vectorizer.fit_transform(sentence_texts)
        except ValueError as exc:
            return {
                "match_found": False,
                "summary": "",
                "points": [],
                "error": f"Failed to vectorize sentences: {exc}",
            }

        # Score each sentence by mean TF-IDF weight (topic distinctiveness).
        scores = np.asarray(sentence_matrix.mean(axis=1)).ravel()

        # Rank sentences by importance score, descending.
        order = np.argsort(-scores)

        # Select top sentences, deduplicating near-duplicates.
        selected_indices: List[int] = []
        selected_vectors = []
        for idx in order:
            if len(selected_indices) >= max_points:
                break
            sentence_idx = int(idx)
            sentence_vec = sentence_matrix[sentence_idx]

            is_duplicate = False
            for sel_vec in selected_vectors:
                sim = float((sentence_vec @ sel_vec.T).toarray()[0][0])
                if sim > 0.85:
                    is_duplicate = True
                    break

            if not is_duplicate:
                selected_indices.append(sentence_idx)
                selected_vectors.append(sentence_vec)

        # Order selected points by page for readability.
        selected_indices.sort(
            key=lambda i: (
                sentence_data[i]["page"],
                sentence_data[i]["chunk_index"],
            )
        )

        points = []
        for sentence_idx in selected_indices:
            s = sentence_data[sentence_idx]
            points.append(
                {
                    "text": s["text"],
                    "page": s["page"],
                    "score": round(float(scores[sentence_idx]), 4),
                }
            )

        summary = "\n".join(f"• {p['text']}" for p in points)

        return {
            "match_found": True,
            "summary": summary,
            "points": points,
            "error": None,
        }

    def search(
        self, query: str, max_results: int = 10
    ) -> Dict[str, Any]:
        """Search the indexed PDF text for a query string (case-insensitive).

        Returns matching snippets with their source page numbers. Reuses the
        already-indexed chunks — no re-upload or re-processing required.

        Args:
            query: The search term to look for.
            max_results: Maximum number of matches to return.

        Returns:
            A dict with:
                - matches: list of {"snippet": str, "page": int} dicts
                - query: str  (the normalized search query)
                - count: int  (number of matches returned)
                - error: str | None
        """
        if self.embeddings is None or not self.chunks:
            return {
                "matches": [],
                "query": query or "",
                "count": 0,
                "error": (
                    "No PDF has been uploaded yet. Please upload a PDF first."
                ),
            }

        if not query or not query.strip():
            return {
                "matches": [],
                "query": query or "",
                "count": 0,
                "error": "Please enter a search term.",
            }

        query_lower = query.strip().lower()
        snippet_radius = 80

        matches: List[Dict[str, Any]] = []
        for chunk_index, (chunk_text, page) in enumerate(
            zip(self.chunks, self.chunk_pages)
        ):
            chunk_lower = chunk_text.lower()
            start = 0
            while True:
                pos = chunk_lower.find(query_lower, start)
                if pos == -1:
                    break
                snippet_start = max(0, pos - snippet_radius)
                snippet_end = min(len(chunk_text), pos + len(query) + snippet_radius)
                snippet = chunk_text[snippet_start:snippet_end]
                if snippet_start > 0:
                    snippet = "…" + snippet
                if snippet_end < len(chunk_text):
                    snippet = snippet + "…"
                matches.append(
                    {
                        "snippet": snippet,
                        "page": page,
                    }
                )
                start = pos + len(query_lower)
                if len(matches) >= max_results:
                    break
            if len(matches) >= max_results:
                break

        return {
            "matches": matches,
            "query": query.strip(),
            "count": len(matches),
            "error": None,
        }

    def analytics(self) -> Dict[str, Any]:
        """Compute analytics for the indexed PDF document.

        Returns page count, word count, character count, average words per
        page, and the top-10 most frequent meaningful words (stop words
        excluded, case-insensitive, punctuation ignored).

        Reuses the raw extracted page text stored during upload.
        """
        if self.embeddings is None or not self.chunks:
            return {
                "pages": 0,
                "words": 0,
                "characters": 0,
                "avg_words_per_page": 0.0,
                "top_words": [],
                "document": self.document_name or "uploaded PDF",
                "error": (
                    "No PDF has been uploaded yet. Please upload a PDF first."
                ),
            }

        # Use raw extracted pages if available, otherwise fall back to chunks.
        if self.pages:
            total_pages = len(self.pages)
            full_text = "\n".join(
                p.get("text", "") for p in self.pages
            )
        else:
            total_pages = len(set(self.chunk_pages)) or 1
            full_text = "\n".join(self.chunks)

        if total_pages == 0:
            total_pages = 1

        # Word count (case-insensitive, punctuation ignored for tokenization).
        words = full_text.split()
        total_words = len(words)
        total_chars = len(full_text)
        avg_words_per_page = (
            round(total_words / total_pages, 2) if total_pages > 0 else 0.0
        )

        # Stop words set (common English words to exclude from top words).
        stop_words = {
            "the", "a", "an", "and", "or", "but", "in", "on", "at", "to",
            "for", "of", "with", "by", "from", "is", "are", "was", "were",
            "be", "been", "being", "have", "has", "had", "do", "does", "did",
            "will", "would", "could", "should", "may", "might", "shall",
            "can", "need", "dare", "ought", "used", "it", "its", "this",
            "that", "these", "those", "i", "me", "my", "myself", "we", "our",
            "ours", "ourselves", "you", "your", "yours", "yourself",
            "yourselves", "he", "him", "his", "himself", "she", "her", "hers",
            "herself", "they", "them", "their", "theirs", "themselves",
            "what", "which", "who", "whom", "whose", "when", "where", "why",
            "how", "all", "each", "every", "both", "few", "more", "most",
            "other", "some", "such", "no", "nor", "not", "only", "own",
            "same", "so", "than", "too", "very", "just", "because", "as",
            "until", "while", "during", "before", "after", "above", "below",
            "between", "through", "into", "out", "off", "over", "under",
            "again", "further", "then", "once", "here", "there", "any",
            "if", "about", "up", "down", "any", "also", "am", "an", "are",
            "as", "at", "be", "by", "do", "go", "he", "if", "in", "is",
            "it", "me", "my", "no", "of", "on", "or", "so", "to", "up",
            "us", "we", "an", "as", "at", "be", "by", "do", "go", "he",
            "if", "in", "is", "it", "me", "my", "no", "of", "on", "or",
            "so", "to", "up", "us", "we", "about", "above", "after",
            "again", "against", "all", "am", "an", "and", "any", "are",
            "as", "at", "be", "because", "been", "before", "being",
            "below", "between", "both", "but", "by", "can", "did", "do",
            "does", "doing", "down", "during", "each", "few", "for",
            "from", "further", "had", "has", "have", "having", "he", "her",
            "here", "hers", "herself", "him", "himself", "his", "how",
            "i", "if", "in", "into", "is", "it", "its", "itself", "just",
            "me", "more", "most", "my", "myself", "no", "nor", "not",
            "now", "of", "off", "on", "once", "only", "or", "other",
            "our", "ours", "ourselves", "out", "over", "own", "same",
            "she", "should", "so", "some", "such", "than", "that", "the",
            "their", "theirs", "them", "themselves", "then", "there",
            "these", "they", "this", "those", "through", "to", "too",
            "under", "until", "up", "very", "was", "we", "were", "what",
            "when", "where", "which", "while", "who", "whom", "why",
            "will", "with", "you", "your", "yours", "yourself",
            "yourselves", "also", "just", "even", "back", "still", "way",
            "get", "got", "make", "made", "take", "took", "come", "came",
            "see", "saw", "know", "knew", "think", "thought", "look",
            "looked", "want", "wanted", "give", "gave", "use", "used",
            "find", "found", "tell", "told", "ask", "asked", "work",
            "worked", "seem", "seemed", "feel", "felt", "try", "tried",
            "leave", "left", "call", "called",
        }

        # Tokenize: split on non-alphanumeric, lowercase, strip punctuation.
        word_counts: Dict[str, int] = {}
        for raw_word in words:
            w = raw_word.lower().strip(".,!?;:\"'()-")
            if len(w) >= 3 and w.isalpha() and w not in stop_words:
                word_counts[w] = word_counts.get(w, 0) + 1

        # Sort by count descending, then word ascending for tie-breaking.
        sorted_words = sorted(
            word_counts.items(), key=lambda x: (-x[1], x[0])
        )
        top_words = [
            {"word": w, "count": c} for w, c in sorted_words[:10]
        ]

        return {
            "pages": total_pages,
            "words": total_words,
            "characters": total_chars,
            "avg_words_per_page": avg_words_per_page,
            "top_words": top_words,
            "document": self.document_name or "uploaded PDF",
            "error": None,
        }

    def generate_quiz(self, num_questions: int = 5) -> Dict[str, Any]:
        """Generate extractive fill-in-the-blank MCQs from the uploaded PDF.

        Returns a dict with ``questions`` (list of {question, options, correct_index}),
        ``count``, ``document``, and ``error``.
        """
        if self.embeddings is None or not self.chunks:
            return {
                "questions": [],
                "count": 0,
                "document": self.document_name or "uploaded PDF",
                "error": "No PDF has been uploaded yet. Please upload a PDF first.",
            }

        # Use raw extracted pages if available.
        if self.pages:
            full_text = "\n".join(p.get("text", "") for p in self.pages)
        else:
            full_text = "\n".join(self.chunks)

        # Split into sentences.
        import re
        sentences = re.split(r"(?<=[.!?])\s+", full_text)
        sentences = [s.strip() for s in sentences if len(s.split()) >= 6]

        # Collect meaningful words (>=4 chars, alpha) for distractors.
        words = [w.lower() for w in re.findall(r"\b[a-zA-Z]{4,}\b", full_text)]
        # Frequency for distractor selection (most common first).
        from collections import Counter
        word_counts = Counter(words)
        candidate_distractors = [w for w, _ in word_counts.most_common(30)]

        questions = []
        used_sentences = set()
        used_answers = set()

        for sent in sentences:
            if len(questions) >= num_questions:
                break
            # Pick a meaningful word to blank out (not a stop word).
            stop = {
                "this", "that", "with", "from", "have", "been", "were", "they",
                "their", "them", "these", "those", "which", "when", "where",
                "what", "will", "would", "could", "should", "about", "into",
                "over", "under", "after", "before", "between", "through",
            }
            tokens = re.findall(r"\b[a-zA-Z]{4,}\b", sent)
            candidates = [t for t in tokens if t.lower() not in stop]
            if not candidates:
                continue
            # Pick the least common candidate to make a good blank.
            answer = min(candidates, key=lambda t: word_counts.get(t.lower(), 0))
            answer_lower = answer.lower()
            if answer_lower in used_answers:
                continue
            if sent in used_sentences:
                continue

            # Build question with blank.
            question_text = sent.replace(answer, "_____", 1)
            if "_____" not in question_text:
                continue

            # Distractors: pick 3 words from candidate_distractors not equal to answer.
            distractors = []
            for d in candidate_distractors:
                if d != answer_lower and d not in distractors:
                    distractors.append(d)
                if len(distractors) >= 3:
                    break
            if len(distractors) < 3:
                # Pad with generic distractors.
                for d in ["system", "process", "method", "model", "data"]:
                    if d != answer_lower and d not in distractors:
                        distractors.append(d)
                    if len(distractors) >= 3:
                        break
            if len(distractors) < 3:
                continue

            options = [answer_lower] + distractors[:3]
            # Shuffle options deterministically by rotating.
            # Keep correct answer at a fixed position 0 for simplicity? Better shuffle.
            import random
            random.seed(hash(sent) % 10000)
            random.shuffle(options)
            correct_index = options.index(answer_lower)

            questions.append({
                "question": question_text,
                "options": options,
                "correct_index": correct_index,
            })
            used_sentences.add(sent)
            used_answers.add(answer_lower)

        if len(questions) < 3:
            return {
                "questions": [],
                "count": 0,
                "document": self.document_name or "uploaded PDF",
                "error": "Insufficient PDF content to generate a quiz.",
            }

        return {
            "questions": questions,
            "count": len(questions),
            "document": self.document_name or "uploaded PDF",
            "error": None,
        }

"""Skill Path AI — Flask backend.

Serves the knowledge-agent website and exposes JSON question-answer endpoints:
- /api/ask    : TF-IDF retrieval from the local knowledge base (no API key)
- /api/upload-pdf : extract text from an uploaded PDF and index it
- /api/ask-pdf: RAG over the uploaded PDF using local TF-IDF + extractive QA (no API key)

Retrieval logic lives in utils/ (knowledge_agent.py, rag.py, pdf_utils.py).
All errors return JSON, never HTML.
"""

from __future__ import annotations

import io
import logging
import os
import traceback
from typing import Any, Dict

from flask import Flask, jsonify, render_template, request

from utils.knowledge_agent import KnowledgeAgent
from utils.pdf_utils import (
    MAX_PDF_SIZE,
    PdfExtractionError,
    chunk_text_with_pages,
    extract_pages_from_pdf,
    extract_text_from_pdf,
    is_pdf_file,
)
from utils.rag import CHUNK_OVERLAP, CHUNK_SIZE, RagError, RagIndex, ensure_embedding_model_loaded

# --------------------------------------------------------------------------- #
# Application setup
# --------------------------------------------------------------------------- #
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KNOWLEDGE_PATH = os.path.join(BASE_DIR, "data", "knowledge.json")

app = Flask(__name__, template_folder="templates", static_folder="static")

# Request-size limit: PDF uploads need more room than a small JSON payload.
app.config["MAX_CONTENT_LENGTH"] = 6 * 1024 * 1024  # 6 MB

# Maximum accepted question length.
MAX_QUESTION_LENGTH = 1000

# Configure logging: concise, no secrets, no PDF contents.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("skill-path-ai")


def _log_exception(context: str, exc: Exception) -> str:
    """Log a sanitized traceback and return the exception type name.

    Never logs API keys, PDF contents, or user-uploaded data.
    The full traceback is logged so Render logs show the actual failure.
    """
    tb_lines = traceback.format_exception(type(exc), exc, exc.__traceback__)
    full_tb = "".join(tb_lines)
    logger.error("%s: %s\n%s", context, exc, full_tb)
    return exc.__class__.__name__


# --------------------------------------------------------------------------- #
# Shared instances
# --------------------------------------------------------------------------- #
knowledge_agent = KnowledgeAgent(
    knowledge_path=KNOWLEDGE_PATH,
    similarity_threshold=0.25,
)

try:
    knowledge_agent.load()
except Exception:  # pragma: no cover - startup safeguard
    knowledge_agent = None  # type: ignore[assignment]

rag_index = RagIndex()


def _json_error(message: str, status: int, **extra: Any) -> Any:
    payload: Dict[str, Any] = {"error": message, "match_found": False, "answer": message}
    payload.update(extra)
    return jsonify(payload), status


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@app.route("/")
def index() -> str:
    """Render the home page with the question-answer interface."""
    return render_template("index.html")


@app.route("/about")
def about() -> str:
    """Render the About page explaining how the knowledge agent works."""
    return render_template("about.html")


@app.route("/api/ask", methods=["POST"])
def ask() -> Any:
    """Handle knowledge-base questions (TF-IDF retrieval, no API key needed)."""
    if knowledge_agent is None:
        return _json_error("Knowledge base is not available.", 503)

    if not request.is_json:
        return _json_error("Request must be JSON.", 415)

    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    question = payload.get("question", "")

    if not isinstance(question, str):
        return _json_error("Question must be a string.", 400)

    question = question.strip()
    if not question:
        return _json_error("Question cannot be empty.", 400)

    if len(question) > MAX_QUESTION_LENGTH:
        return _json_error(
            f"Question is too long (maximum {MAX_QUESTION_LENGTH} characters).", 400
        )

    try:
        result = knowledge_agent.answer(question)
    except Exception as exc:  # pragma: no cover - defensive
        exc_type = _log_exception("/api/ask", exc)
        return _json_error(
            "Unable to process your question. Please try again.", 500,
            exception_type=exc_type,
        )

    status = 200 if result.get("error") is None else 500
    return jsonify(result), status


@app.route("/api/warmup", methods=["POST"])
def warmup() -> Any:
    """Pre-flight check (no-op; local TF-IDF needs no model pre-load).

    Always returns JSON success. The TF-IDF vectorizer is built on first PDF
    upload, so there is nothing to download or warm up here.
    """
    try:
        result = ensure_embedding_model_loaded()
    except Exception as exc:  # pragma: no cover - defense in depth
        exc_type = _log_exception("/api/warmup", exc)
        return _json_error(
            f"Warmup failed: {exc}", 500,
            exception_type=exc_type,
        )
    if result["error"]:
        _log_exception("/api/warmup", RuntimeError(result["error"]))
        return _json_error(result["error"], 500)
    return jsonify(
        {
            "match_found": True,
            "answer": "PDF question answering is ready (local, no API key).",
            "error": None,
        }
    ), 200


@app.route("/api/upload-pdf", methods=["POST"])
def upload_pdf() -> Any:
    """Accept a PDF, extract text, and index its chunks for RAG.

    Expects multipart/form-data with a file field named ``pdf``.
    Every error returns JSON, never HTML.
    """
    logger.info("PDF upload requested")
    global rag_index

    file = request.files.get("pdf")
    if file is None:
        return _json_error("No file uploaded. Please choose a PDF file.", 400)

    filename = file.filename or ""
    logger.info("Uploading PDF: %s", filename)

    try:
        data = file.read()
    except Exception as exc:
        exc_type = _log_exception("PDF read", exc)
        return _json_error("Could not read the uploaded file.", 500,
                           exception_type=exc_type)

    if not data:
        return _json_error("The uploaded file is empty.", 400)

    if len(data) > MAX_PDF_SIZE:
        return _json_error(
            f"PDF is too large (maximum {MAX_PDF_SIZE // (1024 * 1024)} MB).", 413
        )

    if not is_pdf_file(filename, file.mimetype, data):
        return _json_error("Only PDF files are supported.", 400)

    try:
        pages = extract_pages_from_pdf(data)
    except PdfExtractionError as exc:
        return _json_error(str(exc), 400)
    except MemoryError as exc:
        _log_exception("PDF extraction", exc)
        return _json_error(
            "Out of memory while reading the PDF. Try a smaller file.", 500
        )
    except Exception as exc:
        exc_type = _log_exception("PDF extraction", exc)
        return _json_error("Could not process the PDF file.", 500,
                           exception_type=exc_type)

    total_chars = sum(len(p.get("text", "")) for p in pages)
    logger.info("Extracted %d pages, %d characters from PDF", len(pages), total_chars)

    # Chunk each page's text and tag chunks with their source page number.
    page_chunks = chunk_text_with_pages(pages, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)

    # Build a fresh index for this upload so the TF-IDF vectorizer is fitted
    # only on this PDF's chunks. Previous uploads never affect the new index.
    new_index = RagIndex()
    try:
        chunk_count = new_index.add_document(page_chunks, document_name=filename)
    except RagError as exc:
        return _json_error(str(exc), 400)
    except MemoryError as exc:
        _log_exception("PDF indexing", exc)
        return _json_error(
            "Out of memory while indexing the PDF. Try a smaller file.", 500
        )
    except Exception as exc:
        exc_type = _log_exception("PDF indexing", exc)
        return _json_error("Could not index the PDF document.", 500,
                           exception_type=exc_type)

    # Swap in the new index only after successful processing; a failed upload
    # leaves the previous active index untouched.
    new_index.pages = pages
    rag_index = new_index

    logger.info("PDF indexed: %d chunks", chunk_count)

    return jsonify(
        {
            "match_found": True,
            "answer": f"PDF '{filename}' processed successfully.",
            "document": filename,
            "chunks": chunk_count,
            "pages": len(pages),
            "error": None,
        }
    ), 200


@app.route("/api/ask-pdf", methods=["POST"])
def ask_pdf() -> Any:
    """Answer a question using the uploaded PDF via RAG (embeddings + LLM)."""
    if rag_index.embeddings is None or not rag_index.chunks:
        return _json_error(
            "No PDF has been uploaded yet. Please upload a PDF first.", 409
        )

    if not request.is_json:
        return _json_error("Request must be JSON.", 415)

    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    question = payload.get("question", "")

    if not isinstance(question, str):
        return _json_error("Question must be a string.", 400)

    question = question.strip()
    if not question:
        return _json_error("Question cannot be empty.", 400)

    if len(question) > MAX_QUESTION_LENGTH:
        return _json_error(
            f"Question is too long (maximum {MAX_QUESTION_LENGTH} characters).", 400
        )

    try:
        result = rag_index.answer(question)
    except RagError as exc:
        return _json_error(str(exc), 500)
    except MemoryError as exc:
        _log_exception("PDF Q&A", exc)
        return _json_error(
            "Out of memory while answering. Try a shorter question or smaller PDF.",
            500,
        )
    except Exception as exc:
        exc_type = _log_exception("PDF Q&A", exc)
        return _json_error("Could not generate an answer from the PDF.", 500,
                           exception_type=exc_type)

    status = 200 if result.get("error") is None else 500
    return jsonify(
        {
            "match_found": result.get("match_found", False),
            "answer": result.get("answer", ""),
            "note": {
                "id": "pdf",
                "topic": rag_index.document_name or "uploaded PDF",
                "status": "verified",
            },
            "score_percent": round(
                max(
                    (s.get("similarity", 0.0) for s in result.get("sources", [])),
                    default=0.0,
                )
                * 100,
                1,
            ),
            "sources": result.get("sources", []),
            "warning": None,
            "error": result.get("error"),
        }
    ), status


@app.route("/api/summary-pdf", methods=["POST"])
def summary_pdf() -> Any:
    """Generate an extractive summary of the uploaded PDF (local TF-IDF).

    Returns bullet-point summary sentences with their source page numbers.
    Requires a PDF to have been uploaded first.
    """
    if rag_index.embeddings is None or not rag_index.chunks:
        return _json_error(
            "No PDF has been uploaded yet. Please upload a PDF first.", 409
        )

    if not request.is_json:
        return _json_error("Request must be JSON.", 415)

    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    max_points_raw = payload.get("max_points", 5)

    try:
        max_points = int(max_points_raw)
    except (TypeError, ValueError):
        return _json_error("max_points must be an integer.", 400)

    if max_points < 1:
        max_points = 1
    if max_points > 20:
        max_points = 20

    try:
        result = rag_index.summarize(max_points=max_points)
    except RagError as exc:
        return _json_error(str(exc), 500)
    except MemoryError as exc:
        _log_exception("PDF summary", exc)
        return _json_error(
            "Out of memory while summarizing. Try a smaller PDF.", 500
        )
    except Exception as exc:
        exc_type = _log_exception("PDF summary", exc)
        return _json_error("Could not summarize the PDF document.", 500,
                           exception_type=exc_type)

    status = 200 if result.get("error") is None else 500
    return jsonify(
        {
            "match_found": result.get("match_found", False),
            "summary": result.get("summary", ""),
            "points": result.get("points", []),
            "document": rag_index.document_name or "uploaded PDF",
            "points_count": len(result.get("points", [])),
            "warning": None,
            "error": result.get("error"),
        }
    ), status


@app.route("/api/search-pdf", methods=["POST"])
def search_pdf() -> Any:
    """Search the uploaded PDF for a query string (case-insensitive).

    Returns matching text snippets with source page numbers.
    Requires a PDF to have been uploaded first.
    """
    if rag_index.embeddings is None or not rag_index.chunks:
        return _json_error(
            "No PDF has been uploaded yet. Please upload a PDF first.", 409
        )

    if not request.is_json:
        return _json_error("Request must be JSON.", 415)

    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    query = payload.get("query", "")

    if not isinstance(query, str):
        return _json_error("Query must be a string.", 400)

    query = query.strip()
    if not query:
        return _json_error("Please enter a search term.", 400)

    if len(query) > MAX_QUESTION_LENGTH:
        return _json_error(
            f"Query is too long (maximum {MAX_QUESTION_LENGTH} characters).", 400
        )

    try:
        result = rag_index.search(query)
    except RagError as exc:
        return _json_error(str(exc), 500)
    except MemoryError as exc:
        _log_exception("PDF search", exc)
        return _json_error(
            "Out of memory while searching. Try a smaller query or PDF.", 500
        )
    except Exception as exc:
        exc_type = _log_exception("PDF search", exc)
        return _json_error("Could not search the PDF document.", 500,
                           exception_type=exc_type)

    return jsonify(
        {
            "matches": result.get("matches", []),
            "query": result.get("query", query),
            "count": result.get("count", 0),
            "document": rag_index.document_name or "uploaded PDF",
            "error": result.get("error"),
        }
    ), 200


@app.route("/api/clear-pdf", methods=["POST"])
def clear_pdf() -> Any:
    """Clear the currently uploaded PDF and reset the RAG index.

    Removes all indexed chunks, embeddings, and document metadata from the
    active rag_index so that no old PDF data affects a future upload.
    """
    global rag_index

    if not request.is_json:
        return _json_error("Request must be JSON.", 415)

    old_document = rag_index.document_name
    rag_index = RagIndex()

    logger.info(
        "PDF cleared: previous document '%s' removed, index reset", old_document
    )

    return jsonify(
        {
            "match_found": True,
            "answer": "PDF cleared successfully.",
            "document": None,
            "error": None,
        }
    ), 200


@app.route("/api/pdf-analytics", methods=["POST"])
def pdf_analytics() -> Any:
    """Return analytics for the uploaded PDF (pages, words, chars, top words)."""
    if rag_index.embeddings is None or not rag_index.chunks:
        return _json_error(
            "No PDF has been uploaded yet. Please upload a PDF first.", 409
        )

    try:
        result = rag_index.analytics()
    except RagError as exc:
        return _json_error(str(exc), 500)
    except MemoryError as exc:
        _log_exception("PDF analytics", exc)
        return _json_error(
            "Out of memory while computing analytics. Try a smaller PDF.", 500
        )
    except Exception as exc:
        exc_type = _log_exception("PDF analytics", exc)
        return _json_error("Could not compute analytics for the PDF.", 500,
                           exception_type=exc_type)

    return jsonify(
        {
            "pages": result.get("pages", 0),
            "words": result.get("words", 0),
            "characters": result.get("characters", 0),
            "avg_words_per_page": result.get("avg_words_per_page", 0.0),
            "top_words": result.get("top_words", []),
            "document": result.get("document", rag_index.document_name or "uploaded PDF"),
            "error": result.get("error"),
        }
    ), 200


@app.route("/api/generate-quiz", methods=["POST"])
def generate_quiz() -> Any:
    """Generate a multiple-choice quiz from the uploaded PDF."""
    if rag_index.embeddings is None or not rag_index.chunks:
        return _json_error(
            "No PDF has been uploaded yet. Please upload a PDF first.", 409
        )

    if not request.is_json:
        return _json_error("Request must be JSON.", 415)

    data = request.get_json(silent=True) or {}
    num_questions = data.get("num_questions", 5)
    try:
        num_questions = int(num_questions)
    except (TypeError, ValueError):
        return _json_error("num_questions must be an integer.", 400)
    if num_questions < 1:
        num_questions = 1
    if num_questions > 10:
        num_questions = 10

    try:
        result = rag_index.generate_quiz(num_questions=num_questions)
    except RagError as exc:
        return _json_error(str(exc), 500)
    except MemoryError as exc:
        _log_exception("Quiz generation", exc)
        return _json_error("Out of memory while generating quiz.", 500)
    except Exception as exc:
        exc_type = _log_exception("Quiz generation", exc)
        return _json_error("Could not generate quiz for the PDF.", 500,
                           exception_type=exc_type)

    if result.get("error") and not result.get("questions"):
        # Insufficient content -> 422
        if "Insufficient" in (result.get("error") or ""):
            return _json_error(result.get("error"), 422)

    return jsonify(
        {
            "questions": result.get("questions", []),
            "count": result.get("count", 0),
            "document": result.get("document", rag_index.document_name or "uploaded PDF"),
            "error": result.get("error"),
        }
    ), 200


@app.errorhandler(404)
def not_found(error: Any) -> Any:
    """Friendly 404 handler."""
    return jsonify({"error": "Page not found."}), 404


@app.errorhandler(413)
def request_too_large(error: Any) -> Any:
    """Handler for oversized request payloads."""
    return jsonify({"error": "Request payload is too large."}), 413


@app.errorhandler(MemoryError)
def out_of_memory(error: Any) -> Any:
    """Handler for out-of-memory errors — always returns JSON, never HTML."""
    _log_exception("MemoryError", error)
    return jsonify(
        {
            "error": "The server ran out of memory processing your request. "
            "Try a smaller file or a shorter question.",
            "match_found": False,
            "answer": "The server ran out of memory processing your request.",
        }
    ), 500


@app.errorhandler(Exception)
def unhandled_exception(error: Any) -> Any:
    """Catch-all handler: every unexpected error returns JSON, never HTML.

    Includes the exception type name so Render logs and the client can
    identify what failed without exposing sensitive details.
    """
    exc_type = _log_exception("Unhandled exception", error)
    return _json_error(
        "An unexpected error occurred. Please try again or contact support.",
        500,
        exception_type=exc_type,
    )


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    # Debug mode is only for local development, never production.
    app.run(host="127.0.0.1", port=5000, debug=False)

"""Skill Path AI — Flask backend.

Serves the knowledge-agent website and exposes JSON question-answer endpoints:
- /api/ask    : TF-IDF retrieval from the local knowledge base (no API key)
- /api/upload-pdf : extract text from an uploaded PDF and index it
- /api/ask-pdf: RAG over the uploaded PDF using embeddings + an LLM

Retrieval logic lives in utils/ (knowledge_agent.py, rag.py, pdf_utils.py).
"""

from __future__ import annotations

import io
import os
from typing import Any, Dict

from flask import Flask, jsonify, render_template, request

from utils.knowledge_agent import KnowledgeAgent
from utils.pdf_utils import (
    MAX_PDF_SIZE,
    PdfExtractionError,
    extract_text_from_pdf,
    is_pdf_file,
)
from utils.rag import RagError, RagIndex, ensure_embedding_model_loaded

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

# Single shared knowledge-base agent (TF-IDF). Loaded at startup.
knowledge_agent = KnowledgeAgent(
    knowledge_path=KNOWLEDGE_PATH,
    similarity_threshold=0.25,
)

try:
    knowledge_agent.load()
except Exception:  # pragma: no cover - startup safeguard
    # Defer the error to the request handler so the app still starts and
    # can return a helpful message instead of crashing on import.
    knowledge_agent = None  # type: ignore[assignment]

# In-memory RAG index for uploaded PDFs. The embedding model loads lazily on
# first use so app startup stays fast. Single active document per process.
rag_index = RagIndex()


def _llm_configured() -> bool:
    """Return True if an OpenAI API key appears to be configured."""
    return bool(os.environ.get("OPENAI_API_KEY"))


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
    """Handle knowledge-base questions (TF-IDF retrieval, no API key needed).

    Expects JSON: {"question": "..."}
    Returns JSON with the agent result and an appropriate HTTP status code.
    """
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

    result = knowledge_agent.answer(question)
    status = 200 if result.get("error") is None else 500
    return jsonify(result), status


@app.route("/api/upload-pdf", methods=["POST"])
def upload_pdf() -> Any:
    """Accept a PDF, extract text, and index its chunks for RAG.

    Expects multipart/form-data with a file field named ``pdf``.
    """
    file = request.files.get("pdf")
    if file is None:
        return _json_error("No file uploaded. Please choose a PDF file.", 400)

    filename = file.filename or ""
    data = file.read()

    if not data:
        return _json_error("The uploaded file is empty.", 400)

    if len(data) > MAX_PDF_SIZE:
        return _json_error(
            f"PDF is too large (maximum {MAX_PDF_SIZE // (1024 * 1024)} MB).", 413
        )

    if not is_pdf_file(filename, file.mimetype, data):
        return _json_error("Only PDF files are supported.", 400)

    try:
        text = extract_text_from_pdf(data)
    except PdfExtractionError as exc:
        return _json_error(str(exc), 400)
    except MemoryError as exc:
        return _json_error(
            "Out of memory while reading the PDF. Try a smaller file.", 500
        )
    except Exception as exc:  # pragma: no cover - defensive
        return _json_error(f"Could not process PDF: {exc}", 500)

    try:
        chunk_count = rag_index.add_document(text, document_name=filename)
    except RagError as exc:
        return _json_error(str(exc), 400)
    except MemoryError as exc:
        return _json_error(
            "Out of memory while indexing the PDF. Try a smaller file.", 500
        )

    return jsonify(
        {
            "match_found": True,
            "answer": f"PDF '{filename}' processed successfully.",
            "document": filename,
            "chunks": chunk_count,
            "llm_configured": _llm_configured(),
            "error": None,
        }
    ), 200


@app.route("/api/warmup", methods=["POST"])
def warmup() -> Any:
    """Pre-load the embedding model into memory.

    Calling this before the first PDF upload ensures PyTorch + model weights
    are already resident, so the upload request doesn't have to pay the
    one-time model-download/load cost mid-request (which can OOM on
    low-memory instances).
    """
    result = ensure_embedding_model_loaded()
    if result["error"]:
        return _json_error(result["error"], 500)
    return jsonify(
        {
            "match_found": True,
            "answer": "Embedding model is ready.",
            "error": None,
        }
    ), 200


@app.route("/api/ask-pdf", methods=["POST"])
def ask_pdf() -> Any:
    """Answer a question using the uploaded PDF via RAG (embeddings + LLM).

    Expects JSON: {"question": "..."}
    Returns JSON with the answer, retrieved sources, and match status.
    """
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

    if not _llm_configured():
        return _json_error(
            "PDF-based Q&A requires OPENAI_API_KEY to be configured. "
            "The knowledge base (TF-IDF) works without a key.",
            503,
        )

    try:
        result = rag_index.answer(question)
    except RagError as exc:
        return _json_error(str(exc), 500)
    except MemoryError as exc:
        return _json_error(
            "Out of memory while answering. Try a shorter question or smaller PDF.",
            500,
        )

    # Normalize the RAG response into the same shape the frontend expects.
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
    return jsonify(
        {
            "error": "The server ran out of memory processing your request. "
            "Try a smaller file or a shorter question.",
            "match_found": False,
            "answer": "The server ran out of memory processing your request.",
        }
    ), 500


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    # Debug mode is only for local development, never production.
    app.run(host="127.0.0.1", port=5000, debug=False)

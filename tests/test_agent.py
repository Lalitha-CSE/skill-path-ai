"""Unit tests for the Skill Path AI knowledge agent and Flask routes."""

import io
import json
import os
import sys
import unittest
from unittest import mock

import numpy as np

from openai import RateLimitError, APIConnectionError, AuthenticationError  # noqa: E402

# Ensure the project root is importable when tests run from the tests folder.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import app as app_module  # noqa: E402
from app import app, knowledge_agent  # noqa: E402
from utils.knowledge_agent import KnowledgeAgent, KnowledgeAgentError  # noqa: E402
from utils.pdf_utils import (
    chunk_text,
    extract_text_from_pdf,
    is_pdf_file,
    MAX_PDF_SIZE,
    PdfExtractionError,
)  # noqa: E402
from utils.rag import (  # noqa: E402
    RagError,
    RagIndex,
    ensure_embedding_model_loaded,
    _default_embedder,
    reset_embedding_model,
)


def _make_pdf(text: str) -> bytes:
    """Build a minimal one-page PDF containing the given text."""
    safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    content = f"BT /F1 12 Tf 72 720 Td ({safe}) Tj ET"
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        "/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        f"<< /Length {len(content)} >>\nstream\n{content}\nendstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, obj in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf += f"{i} 0 obj\n{obj}\nendobj\n".encode()
    xref_pos = len(pdf)
    n = len(objects) + 1
    pdf += f"xref\n0 {n}\n".encode()
    pdf += b"0000000000 65535 f \n"
    for off in offsets:
        pdf += f"{off:010d} 00000 n \n".encode()
    pdf += (
        f"trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n"
    ).encode()
    return bytes(pdf)


def _fake_embedder(texts):
    """Deterministic word-hash embeddings (offline stand-in for sentence-transformers)."""
    dim = 64
    vecs = []
    for t in texts:
        v = np.zeros(dim)
        for word in (t or "").lower().split():
            h = int(__import__("hashlib").md5(word.encode()).hexdigest(), 16) % dim
            v[h] += 1.0
        norm = np.linalg.norm(v)
        if norm > 0:
            v = v / norm
        vecs.append(v)
    return np.array(vecs)


def _fake_llm(prompt):
    """Canned LLM response that echoes that it used the document context."""
    return "Fake answer generated from the uploaded document context."


def _make_openai_client(embedding=(0.1, 0.2, 0.3)):
    """Build an OpenAI client stub whose embeddings.create returns fixed vectors.

    No real network call is made.
    """
    client = mock.MagicMock()

    def create(**kwargs):
        inputs = kwargs["input"]
        if isinstance(inputs, str):
            inputs = [inputs]
        data = [
            mock.MagicMock(embedding=list(embedding), index=i)
            for i in range(len(inputs))
        ]
        return mock.MagicMock(data=data)

    client.embeddings.create = mock.MagicMock(side_effect=create)
    return client


class PdfUtilsTests(unittest.TestCase):
    """Tests for PDF extraction and chunking."""

    def test_is_pdf_file_accepts_pdf(self):
        self.assertTrue(is_pdf_file("doc.pdf", "application/pdf", _make_pdf("hello")))

    def test_is_pdf_file_rejects_non_pdf(self):
        self.assertFalse(is_pdf_file("doc.txt", "text/plain", b"hello"))
        self.assertFalse(is_pdf_file("doc.pdf", "application/pdf", b"not a pdf"))

    def test_chunk_text_empty(self):
        self.assertEqual(chunk_text(""), [])

    def test_chunk_text_splits_long_text(self):
        text = " ".join(f"Sentence number {i} about machine learning." for i in range(1, 50))
        chunks = chunk_text(text, chunk_size=200, overlap=40)
        self.assertGreater(len(chunks), 1)
        for c in chunks:
            self.assertTrue(c.strip())
        # Chunks should not be absurdly large beyond chunk_size + one sentence.
        self.assertLessEqual(max(len(c) for c in chunks), 200 + 200)

    def test_extract_text_from_pdf(self):
        pdf_bytes = _make_pdf("Hello RAG world this is a test document.")
        text = extract_text_from_pdf(pdf_bytes)
        self.assertIn("Hello RAG world", text)

    def test_extract_text_from_pdf_empty_raises(self):
        # A PDF with no text content should raise.
        empty_pdf = _make_pdf("   ")
        with self.assertRaises(Exception):
            extract_text_from_pdf(empty_pdf)


class PdfRagApiTests(unittest.TestCase):
    """Tests for PDF upload and RAG question answering (offline stubs)."""

    def setUp(self):
        app.testing = True
        self.client = app.test_client()
        # Replace the RAG index with stubbed embedder/LLM so tests are fast and offline.
        app_module.rag_index = RagIndex(embedder=_fake_embedder, llm=_fake_llm)
        self._env = mock.patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"})
        self._env.start()
        self.addCleanup(self._env.stop)

    def _upload(self, pdf_bytes: bytes, filename: str = "doc.pdf"):
        return self.client.post(
            "/api/upload-pdf",
            data={"pdf": (io.BytesIO(pdf_bytes), filename)},
            content_type="multipart/form-data",
        )

    def test_upload_pdf_success(self):
        resp = self._upload(_make_pdf("Machine learning models learn patterns from data."))
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data["match_found"])
        self.assertGreater(data["chunks"], 0)
        self.assertEqual(data["document"], "doc.pdf")
        self.assertTrue(data["llm_configured"])

    def test_upload_pdf_rejects_non_pdf(self):
        resp = self.client.post(
            "/api/upload-pdf",
            data={"pdf": (io.BytesIO(b"not a pdf"), "doc.txt")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 400)

    def test_upload_pdf_rejects_empty(self):
        resp = self._upload(b"", "empty.pdf")
        self.assertEqual(resp.status_code, 400)

    def test_ask_pdf_without_upload_returns_409(self):
        resp = self.client.post(
            "/api/ask-pdf",
            data=json.dumps({"question": "hello"}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 409)

    def test_ask_pdf_with_document_returns_answer(self):
        self._upload(_make_pdf("Machine learning models learn patterns from data for predictions."))
        resp = self.client.post(
            "/api/ask-pdf",
            data=json.dumps({"question": "machine learning"}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data["match_found"])
        self.assertGreater(len(data["answer"]), 0)
        self.assertEqual(data["note"]["topic"], "doc.pdf")
        self.assertIsInstance(data["sources"], list)
        self.assertGreater(len(data["sources"]), 0)

    def test_ask_pdf_unrelated_returns_not_found(self):
        self._upload(_make_pdf("Machine learning models learn patterns from data."))
        resp = self.client.post(
            "/api/ask-pdf",
            data=json.dumps({"question": "xyz qqq zzz"}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertFalse(data["match_found"])
        self.assertIn("not found", (data["answer"] or "").lower())

    def test_upload_pdf_rejects_oversized(self):
        """PDF larger than MAX_PDF_SIZE is rejected with JSON 413."""
        big = b"%PDF-1.4\n" + b"\x00" * (MAX_PDF_SIZE + 1)
        resp = self.client.post(
            "/api/upload-pdf",
            data={"pdf": (io.BytesIO(big), "big.pdf")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 413)
        data = resp.get_json()
        self.assertIsInstance(data, dict)
        self.assertIn("error", data)
        self.assertFalse(data.get("match_found", True))

    def test_upload_pdf_rejects_too_many_pages(self):
        """PDF with more than MAX_PDF_PAGES is rejected with JSON 400."""
        from unittest import mock
        with mock.patch("app.extract_text_from_pdf") as mock_extract:
            mock_extract.side_effect = PdfExtractionError(
                "The PDF has 100 pages but only the first 40 can be processed."
            )
            resp = self.client.post(
                "/api/upload-pdf",
                data={"pdf": (io.BytesIO(_make_pdf("x")), "many_pages.pdf")},
                content_type="multipart/form-data",
            )
        self.assertEqual(resp.status_code, 400)
        data = resp.get_json()
        self.assertIsInstance(data, dict)
        self.assertIn("error", data)

    def test_memory_error_returns_json_not_html(self):
        """The MemoryError error handler returns JSON, not an HTML page."""
        from unittest import mock
        with mock.patch("app.rag_index") as mock_rag:
            mock_rag.embeddings = "not-none"
            mock_rag.chunks = ["chunk"]
            mock_rag.answer.side_effect = MemoryError("out of memory")
            resp = self.client.post(
                "/api/ask-pdf",
                data=json.dumps({"question": "machine learning"}),
                content_type="application/json",
            )
        self.assertEqual(resp.status_code, 500)
        data = resp.get_json()
        self.assertIsInstance(data, dict)
        self.assertIn("error", data)
        self.assertFalse(data.get("match_found", True))
        # Confirm it is JSON (content-type application/json) not HTML.
        self.assertEqual(resp.content_type, "application/json")

    def test_warmup_returns_200_when_model_loads(self):
        """POST /api/warmup returns 200 when the embedding model loads."""
        from unittest import mock
        with mock.patch("app.ensure_embedding_model_loaded") as mock_warmup:
            mock_warmup.return_value = {"loaded": True, "error": None}
            resp = self.client.post(
                "/api/warmup",
                data=json.dumps({}),
                content_type="application/json",
            )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data["match_found"])
        self.assertIsNone(data["error"])

    def test_warmup_returns_500_when_model_fails(self):
        """POST /api/warmup returns 500 when the model fails to load."""
        from unittest import mock
        with mock.patch("app.ensure_embedding_model_loaded") as mock_warmup:
            mock_warmup.return_value = {
                "loaded": False,
                "error": "Out of memory while loading the embedding model.",
            }
            resp = self.client.post(
                "/api/warmup",
                data=json.dumps({}),
                content_type="application/json",
            )
        self.assertEqual(resp.status_code, 500)
        data = resp.get_json()
        self.assertFalse(data["match_found"])
        self.assertIn("Out of memory", data["error"])

    def test_upload_pdf_unhandled_exception_returns_json(self):
        """An unexpected exception during upload returns JSON 500, not HTML."""
        from unittest import mock
        with mock.patch("app.rag_index") as mock_rag:
            mock_rag.embeddings = None
            mock_rag.chunks = []
            mock_rag.add_document.side_effect = ValueError("unexpected chunking error")
            resp = self.client.post(
                "/api/upload-pdf",
                data={"pdf": (io.BytesIO(_make_pdf("hello world")), "test.pdf")},
                content_type="multipart/form-data",
            )
        self.assertEqual(resp.status_code, 500)
        data = resp.get_json()
        self.assertIsInstance(data, dict)
        self.assertIn("error", data)
        self.assertFalse(data.get("match_found", True))
        self.assertEqual(resp.content_type, "application/json")
        # The exception type should be included for debugging.
        self.assertEqual(data.get("exception_type"), "ValueError")

    def test_warmup_returns_500_when_key_missing(self):
        """POST /api/warmup returns 500 when OPENAI_API_KEY is not configured."""
        from unittest import mock
        with mock.patch("app.ensure_embedding_model_loaded") as mock_warmup:
            mock_warmup.return_value = {
                "loaded": False,
                "error": "OPENAI_API_KEY is not set. Configure it in your "
                "environment (or Render dashboard) to use PDF-based RAG embeddings.",
            }
            resp = self.client.post(
                "/api/warmup",
                data=json.dumps({}),
                content_type="application/json",
            )
        self.assertEqual(resp.status_code, 500)
        data = resp.get_json()
        self.assertFalse(data["match_found"])
        self.assertIn("OPENAI_API_KEY", data["error"])

    def test_warmup_returns_500_when_openai_config_fails(self):
        """POST /api/warmup returns JSON 500 when the OpenAI client fails to configure."""
        from unittest import mock
        with mock.patch("utils.rag._get_openai_client") as mock_client:
            mock_client.side_effect = RagError(
                "OPENAI_API_KEY is not set. Configure it in your environment."
            )
            resp = self.client.post(
                "/api/warmup",
                data=json.dumps({}),
                content_type="application/json",
            )
        self.assertEqual(resp.status_code, 500)
        self.assertEqual(resp.content_type, "application/json")
        data = resp.get_json()
        self.assertIsInstance(data, dict)
        self.assertFalse(data.get("match_found", True))
        self.assertIn("error", data)
        self.assertIn("OPENAI_API_KEY", data["error"])

    def test_warmup_then_upload_flow(self):
        """Warmup succeeds, then PDF upload succeeds."""
        from unittest import mock
        # Warmup: model loads fine
        with mock.patch("app.ensure_embedding_model_loaded") as mock_warmup:
            mock_warmup.return_value = {"loaded": True, "error": None}
            r = self.client.post(
                "/api/warmup", data=json.dumps({}), content_type="application/json"
            )
        self.assertEqual(r.status_code, 200)

        # Upload: document indexes fine
        with mock.patch("app.rag_index") as mock_rag:
            mock_rag.embeddings = []
            mock_rag.chunks = []
            mock_rag.add_document.return_value = 3
            resp = self.client.post(
                "/api/upload-pdf",
                data={"pdf": (io.BytesIO(_make_pdf("hello world")), "test.pdf")},
                content_type="multipart/form-data",
            )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data["match_found"])
        self.assertEqual(data["chunks"], 3)
        self.assertEqual(data["document"], "test.pdf")
        self.assertIsNone(data["error"])


class OpenAIEmbeddingTests(unittest.TestCase):
    """Tests for the OpenAI Embeddings-backed embedder (mocked client).

    No real OpenAI API calls are made.
    """

    def setUp(self):
        reset_embedding_model()
        self._env = mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test-key-12345"})
        self._env.start()
        self.addCleanup(self._env.stop)
        self.addCleanup(reset_embedding_model)

    def test_ensure_embedding_model_loaded_with_key(self):
        """A configured API key lets the client configure without a network call."""
        result = ensure_embedding_model_loaded()
        self.assertTrue(result["loaded"])
        self.assertIsNone(result["error"])

    def test_ensure_embedding_model_loaded_without_key(self):
        """A missing API key is reported as not loaded with a clear error."""
        reset_embedding_model()
        with mock.patch.dict(os.environ, {}, clear=True):
            result = ensure_embedding_model_loaded()
        self.assertFalse(result["loaded"])
        self.assertIn("OPENAI_API_KEY", result["error"])

    def test_embedder_returns_normalized_vectors(self):
        """Embedded vectors are unit length so dot product == cosine similarity."""
        with mock.patch("utils.rag._get_openai_client", return_value=_make_openai_client()):
            embed = _default_embedder()
            vectors = embed(["alpha beta gamma", "delta epsilon zeta"])
        self.assertEqual(vectors.shape, (2, 3))
        norms = np.linalg.norm(vectors, axis=1)
        for norm in norms:
            self.assertAlmostEqual(norm, 1.0, places=6)

    def test_embedder_batches_large_input(self):
        """More than EMBEDDING_BATCH_SIZE texts trigger multiple API calls."""
        client = _make_openai_client()
        with mock.patch("utils.rag._get_openai_client", return_value=client):
            embed = _default_embedder()
            texts = ["chunk text here"] * 150  # 2 batches of 100
            vectors = embed(texts)
        self.assertEqual(vectors.shape, (150, 3))
        self.assertEqual(client.embeddings.create.call_count, 2)

    def test_embedder_empty_input(self):
        """Embedding an empty list returns an empty array without an API call."""
        client = _make_openai_client()
        with mock.patch("utils.rag._get_openai_client", return_value=client):
            embed = _default_embedder()
            vectors = embed([])
        self.assertEqual(vectors.shape, (0, 0))
        client.embeddings.create.assert_not_called()

    def test_embedder_missing_key_raises(self):
        """A missing API key raises a useful RagError."""
        reset_embedding_model()
        with mock.patch.dict(os.environ, {}, clear=True):
            embed = _default_embedder()
            with self.assertRaises(RagError) as ctx:
                embed(["hello"])
        self.assertIn("OPENAI_API_KEY", str(ctx.exception))

    def test_embedder_auth_error_raises(self):
        """An invalid API key (401) raises a useful RagError."""
        from openai import AuthenticationError
        client = _make_openai_client()
        client.embeddings.create = mock.Mock(
            side_effect=AuthenticationError(
                message="invalid key", response=mock.MagicMock(), body={}
            )
        )
        with mock.patch("utils.rag._get_openai_client", return_value=client):
            embed = _default_embedder()
            with self.assertRaises(RagError) as ctx:
                embed(["hello"])
        self.assertIn("API key", str(ctx.exception))

    def test_embedder_rate_limit_raises(self):
        """A rate limit (429) raises a useful RagError."""
        client = _make_openai_client()
        client.embeddings.create = mock.Mock(
            side_effect=RateLimitError(
                message="rate limited", response=mock.MagicMock(), body={}
            )
        )
        with mock.patch("utils.rag._get_openai_client", return_value=client):
            embed = _default_embedder()
            with self.assertRaises(RagError) as ctx:
                embed(["hello"])
        self.assertIn("rate limit", str(ctx.exception).lower())

    def test_embedder_network_error_raises(self):
        """A network error raises a useful RagError."""
        client = _make_openai_client()
        client.embeddings.create = mock.Mock(
            side_effect=APIConnectionError(
                message="network down", request=mock.MagicMock()
            )
        )
        with mock.patch("utils.rag._get_openai_client", return_value=client):
            embed = _default_embedder()
            with self.assertRaises(RagError) as ctx:
                embed(["hello"])
        self.assertIn("Network error", str(ctx.exception))

    def test_add_document_uses_openai_embeddings(self):
        """RagIndex.add_document embeds chunks via OpenAI (mocked, no network)."""
        client = _make_openai_client(embedding=(0.5, 0.5, 0.0, 0.0))
        with mock.patch("utils.rag._get_openai_client", return_value=client):
            index = RagIndex()
            count = index.add_document("One. Two. Three. Four. Five.")
        self.assertGreater(count, 0)
        self.assertIsNotNone(index.embeddings)
        self.assertEqual(len(index.chunks), count)
        self.assertEqual(index.embeddings.shape[0], count)
        client.embeddings.create.assert_called()


class KnowledgeAgentTests(unittest.TestCase):
    """Tests for the knowledge retrieval agent."""

    def setUp(self):
        self.agent = KnowledgeAgent(
            knowledge_path=os.path.join(PROJECT_ROOT, "data", "knowledge.json"),
            similarity_threshold=0.25,
        )
        self.agent.load()

    def test_question_matches_existing_note(self):
        """A question about a known topic should match its note."""
        result = self.agent.answer("What is overfitting?")
        self.assertTrue(result["match_found"])
        self.assertIsNotNone(result["note"])
        self.assertGreaterEqual(result["score"], self.agent.similarity_threshold)
        self.assertIn("overfit", (result["answer"] or "").lower())

    def test_unknown_question_triggers_fallback(self):
        """An unrelated question should not be presented as a match."""
        result = self.agent.answer("What is the boiling point of mercury?")
        self.assertFalse(result["match_found"])
        self.assertEqual(result["score"], 0.0)
        self.assertIn("could not find", (result["answer"] or "").lower())

    def test_empty_question(self):
        """An empty question should return a helpful message without a match."""
        result = self.agent.answer("")
        self.assertFalse(result["match_found"])
        self.assertIsNone(result["note"])
        self.assertIn("Please enter a question", result["answer"])

    def test_draft_note_warning(self):
        """A draft note should include a warning."""
        # The AI/ML learning roadmap note is marked as "draft".
        result = self.agent.answer("What is the AI ML learning roadmap?")
        self.assertTrue(result["match_found"])
        self.assertIsNotNone(result["note"])
        self.assertEqual(result["note"]["status"], "draft")
        self.assertIsNotNone(result["warning"])
        self.assertIn("draft", result["warning"].lower())

    def test_missing_knowledge_file(self):
        """A missing knowledge file should raise KnowledgeAgentError."""
        bad_agent = KnowledgeAgent(
            knowledge_path=os.path.join(PROJECT_ROOT, "data", "does_not_exist.json"),
            similarity_threshold=0.25,
        )
        with self.assertRaises(KnowledgeAgentError):
            bad_agent.load()

    def test_malformed_json(self):
        """Malformed JSON should raise KnowledgeAgentError."""
        bad_path = os.path.join(PROJECT_ROOT, "data", "bad.json")
        with open(bad_path, "w", encoding="utf-8") as fh:
            fh.write("{not valid json")
        bad_agent = KnowledgeAgent(
            knowledge_path=bad_path,
            similarity_threshold=0.25,
        )
        try:
            with self.assertRaises(KnowledgeAgentError):
                bad_agent.load()
        finally:
            if os.path.exists(bad_path):
                os.remove(bad_path)

    def test_score_is_percentage(self):
        """The score_percent field should be 0-100."""
        result = self.agent.answer("Explain supervised learning")
        self.assertTrue(result["match_found"])
        self.assertGreaterEqual(result["score_percent"], 0)
        self.assertLessEqual(result["score_percent"], 100)


class FlaskRouteTests(unittest.TestCase):
    """Tests for the Flask application routes."""

    def setUp(self):
        app.testing = True
        self.client = app.test_client()

    def test_home_page(self):
        """The home page should return HTML with status 200."""
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Skill Path AI", response.data)

    def test_about_page(self):
        """The about page should return HTML with status 200."""
        response = self.client.get("/about")
        self.assertEqual(response.status_code, 200)

    def test_question_submission_route(self):
        """The /api/ask route should return JSON for a valid question."""
        response = self.client.post(
            "/api/ask",
            data=json.dumps({"question": "What is Pandas used for?"}),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertIsInstance(data, dict)
        self.assertIn("match_found", data)
        self.assertIn("answer", data)

    def test_api_ask_python_returns_match(self):
        """POST /api/ask with 'What is Python?' returns HTTP 200 and a match."""
        response = self.client.post(
            "/api/ask",
            data=json.dumps({"question": "What is Python?"}),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertIsInstance(data, dict)
        self.assertTrue(data["match_found"])
        self.assertIsNotNone(data["note"])
        self.assertGreaterEqual(data["score_percent"], 0)
        self.assertIsInstance(data["answer"], str)
        self.assertGreater(len(data["answer"]), 0)
        self.assertIsNone(data["error"])

    def test_api_ask_unknown_returns_no_match(self):
        """POST /api/ask with an unrelated question returns match_found: false."""
        response = self.client.post(
            "/api/ask",
            data=json.dumps({"question": "What is the boiling point of mercury?"}),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertFalse(data["match_found"])
        self.assertEqual(data["score_percent"], 0)
        self.assertIn("could not find", (data["answer"] or "").lower())
        self.assertIsNone(data["error"])

    def test_api_ask_machine_learning_returns_match(self):
        """POST /api/ask with 'Explain machine learning' returns HTTP 200 and a match."""
        response = self.client.post(
            "/api/ask",
            data=json.dumps({"question": "Explain machine learning"}),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertTrue(data["match_found"])
        self.assertIsInstance(data["answer"], str)
        self.assertGreater(len(data["answer"]), 0)
        self.assertIsNone(data["error"])
        self.assertIn("machine learning", (data["answer"] or "").lower())

    def test_api_ask_capital_of_france_returns_match(self):
        """POST /api/ask with 'What is the capital of France?' returns HTTP 200 and mentions Paris."""
        response = self.client.post(
            "/api/ask",
            data=json.dumps({"question": "What is the capital of France?"}),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertTrue(data["match_found"])
        self.assertIsInstance(data["answer"], str)
        self.assertGreater(len(data["answer"]), 0)
        self.assertIsNone(data["error"])
        self.assertIn("Paris", data["answer"])

    def test_api_ask_pandas_missing_values_returns_match(self):
        """POST /api/ask with 'Pandas missing values' returns HTTP 200 and a match."""
        response = self.client.post(
            "/api/ask",
            data=json.dumps({"question": "Pandas missing values"}),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertTrue(data["match_found"])
        self.assertIsInstance(data["answer"], str)
        self.assertGreater(len(data["answer"]), 0)
        self.assertIsNone(data["error"])
        answer_lower = (data["answer"] or "").lower()
        self.assertIn("pandas", answer_lower)
        self.assertTrue(
            "dropna" in answer_lower or "fillna" in answer_lower or "isnull" in answer_lower or "isna" in answer_lower,
            "Answer should mention missing-value handling methods",
        )

    def test_api_ask_empty_question_returns_400(self):
        """POST /api/ask with an empty question returns HTTP 400."""
        response = self.client.post(
            "/api/ask",
            data=json.dumps({"question": ""}),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 400)

    def test_api_ask_non_json_returns_415(self):
        """POST /api/ask with non-JSON content returns HTTP 415."""
        response = self.client.post(
            "/api/ask",
            data="not json",
            content_type="text/plain",
        )
        self.assertEqual(response.status_code, 415)

    def test_404_page(self):
        """An unknown route should return a 404 JSON error."""
        response = self.client.get("/does-not-exist")
        self.assertEqual(response.status_code, 404)


if __name__ == "__main__":
    unittest.main()

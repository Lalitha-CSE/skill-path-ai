"""Unit tests for the Skill Path AI knowledge agent and Flask routes."""

import io
import json
import os
import sys
import unittest
from unittest import mock

import numpy as np

# Ensure the project root is importable when tests run from the tests folder.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import app as app_module  # noqa: E402
from app import app, knowledge_agent  # noqa: E402
from utils.knowledge_agent import KnowledgeAgent, KnowledgeAgentError  # noqa: E402
from utils.pdf_utils import (  # noqa: E402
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
    reset_embedding_model,
)  # noqa: E402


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


def _make_multi_page_pdf(pages_text: list) -> bytes:
    """Build a multi-page PDF, one text string per page."""
    num_pages = len(pages_text)
    obj_strings = {}

    # Object 1: Catalog
    obj_strings[1] = "<< /Type /Catalog /Pages 2 0 R >>"

    page_kids = []
    for i in range(num_pages):
        page_obj_num = 3 + i * 3
        content_obj_num = 4 + i * 3
        font_obj_num = 5 + i * 3

        safe = (
            pages_text[i]
            .replace("\\", "\\\\")
            .replace("(", "\\(")
            .replace(")", "\\)")
        )
        content = f"BT /F{font_obj_num} 12 Tf 72 720 Td ({safe}) Tj ET"

        obj_strings[page_obj_num] = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F{font_obj_num} {font_obj_num} 0 R >> >> "
            f"/Contents {content_obj_num} 0 R >>"
        )
        obj_strings[content_obj_num] = (
            f"<< /Length {len(content)} >>\nstream\n{content}\nendstream"
        )
        obj_strings[font_obj_num] = (
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"
        )
        page_kids.append(f"{page_obj_num} 0 R")

    # Object 2: Pages
    obj_strings[2] = (
        f"<< /Type /Pages /Kids [{' '.join(page_kids)}] /Count {num_pages} >>"
    )

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = []
    max_obj = 2 + num_pages * 3

    for obj_num in range(1, max_obj + 1):
        offsets.append(len(pdf))
        pdf += f"{obj_num} 0 obj\n{obj_strings[obj_num]}\nendobj\n".encode()

    xref_pos = len(pdf)
    pdf += f"xref\n0 {max_obj + 1}\n".encode()
    pdf += b"0000000000 65535 f \n"
    for off in offsets:
        pdf += f"{off:010d} 00000 n \n".encode()
    pdf += (
        f"trailer\n<< /Size {max_obj + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n"
    ).encode()
    return bytes(pdf)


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
    """Tests for PDF upload and RAG question answering (offline, no API key)."""

    def setUp(self):
        app.testing = True
        self.client = app.test_client()
        # Use a real local TF-IDF RAG index; no OpenAI key or network needed.
        app_module.rag_index = RagIndex()
        self.addCleanup(app_module.rag_index.clear)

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
        self.assertIsNone(data["error"])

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

    def test_ask_pdf_with_document_returns_extractive_answer(self):
        self._upload(
            _make_pdf(
                "Machine learning models learn patterns from data for predictions. "
                "Supervised learning uses labeled examples to train a model."
            )
        )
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
        # Answer should be extractive text drawn from the uploaded document.
        answer_lower = (data["answer"] or "").lower()
        self.assertIn("machine learning", answer_lower)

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
        with mock.patch("app.extract_pages_from_pdf") as mock_extract:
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
        self.assertEqual(resp.content_type, "application/json")

    def test_warmup_returns_200_when_ready(self):
        """POST /api/warmup returns 200 (local TF-IDF needs no model pre-load)."""
        resp = self.client.post(
            "/api/warmup",
            data=json.dumps({}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data["match_found"])
        self.assertIsNone(data["error"])

    def test_warmup_returns_500_when_check_fails(self):
        """POST /api/warmup returns 500 when the readiness check fails."""
        from unittest import mock
        with mock.patch("app.ensure_embedding_model_loaded") as mock_warmup:
            mock_warmup.return_value = {
                "loaded": False,
                "error": "Readiness check failed.",
            }
            resp = self.client.post(
                "/api/warmup",
                data=json.dumps({}),
                content_type="application/json",
            )
        self.assertEqual(resp.status_code, 500)
        data = resp.get_json()
        self.assertFalse(data["match_found"])
        self.assertIn("Readiness check failed", data["error"])

    def test_upload_pdf_unhandled_exception_returns_json(self):
        """An unexpected exception during upload returns JSON 500, not HTML."""
        from unittest import mock
        with mock.patch(
            "utils.rag.RagIndex.add_document",
            side_effect=ValueError("unexpected chunking error"),
        ):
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
        self.assertEqual(data.get("exception_type"), "ValueError")

    def test_repeated_pdf_uploads_use_fresh_vectorizer(self):
        """Each upload gets a fresh TF-IDF vectorizer; prior PDFs don't leak."""
        # Upload PDF A
        resp_a = self._upload(
            _make_pdf(
                "Machine learning models learn patterns from data for predictions. "
                "Supervised learning uses labeled examples."
            ),
            filename="doc_a.pdf",
        )
        self.assertEqual(resp_a.status_code, 200)

        # Ask about PDF A -> should match A's content
        resp = self.client.post(
            "/api/ask-pdf",
            data=json.dumps({"question": "machine learning predictions"}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 200)
        data_a = resp.get_json()
        self.assertTrue(data_a["match_found"])
        self.assertIn("machine learning", (data_a["answer"] or "").lower())

        # Upload PDF B (fresh index, should not be affected by PDF A)
        resp_b = self._upload(
            _make_pdf(
                "Pandas provides DataFrame objects for data manipulation. "
                "Use dropna to remove missing values and fillna to replace them."
            ),
            filename="doc_b.pdf",
        )
        self.assertEqual(resp_b.status_code, 200)
        self.assertEqual(resp_b.get_json()["document"], "doc_b.pdf")

        # Ask about PDF B -> should match B's content, not A's
        resp = self.client.post(
            "/api/ask-pdf",
            data=json.dumps({"question": "missing values dropna"}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 200)
        data_b = resp.get_json()
        self.assertTrue(data_b["match_found"])
        answer_b = (data_b["answer"] or "").lower()
        self.assertIn("dropna", answer_b)
        self.assertNotIn("machine learning", answer_b)

        # Ask about PDF A after B uploaded -> A's content no longer indexed
        resp = self.client.post(
            "/api/ask-pdf",
            data=json.dumps({"question": "machine learning predictions"}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 200)
        data_after = resp.get_json()
        self.assertNotIn(
            "learn patterns from data", (data_after["answer"] or "")
        )

    def test_repeated_uploads_no_dimension_error(self):
        """Multiple uploads must not raise vectorizer shape/dimension errors."""
        texts = [
            "Alpha beta gamma delta epsilon zeta eta theta.",
            "One two three four five six seven eight nine ten.",
        ]
        for i, text in enumerate(texts, start=1):
            resp = self._upload(
                _make_pdf(text), filename=f"doc_{i}.pdf"
            )
            self.assertEqual(resp.status_code, 200, f"upload {i} failed")
            self.assertGreater(resp.get_json()["chunks"], 0)
        # A final query must succeed with no dimension mismatch.
        resp = self.client.post(
            "/api/ask-pdf",
            data=json.dumps({"question": "alpha beta"}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 200)

    def test_pdf_upload_reports_page_count(self):
        """Upload response includes the number of pages extracted."""
        pdf_bytes = _make_multi_page_pdf(
            ["Page one content about machine learning.", "Page two content about data science."]
        )
        resp = self._upload(pdf_bytes, filename="multi.pdf")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["pages"], 2)
        self.assertGreater(data["chunks"], 0)

    def test_pdf_sources_include_page_numbers(self):
        """Retrieved sources include the correct page number for each chunk."""
        pdf_bytes = _make_multi_page_pdf(
            ["Alpha beta gamma on page one.", "Delta epsilon zeta on page two."]
        )
        self._upload(pdf_bytes, filename="multi.pdf")

        resp = self.client.post(
            "/api/ask-pdf",
            data=json.dumps({"question": "delta epsilon"}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data["match_found"])
        self.assertIsInstance(data["sources"], list)
        self.assertGreater(len(data["sources"]), 0)
        # Every source should have a page number and source text.
        for s in data["sources"]:
            self.assertIn("page", s)
            self.assertIn("text", s)
            self.assertIsInstance(s["page"], int)
            self.assertGreaterEqual(s["page"], 1)
            self.assertIsInstance(s["text"], str)
            self.assertGreater(len(s["text"]), 0)
        # The source for "delta epsilon" should be from page 2.
        page_2_sources = [s for s in data["sources"] if s["page"] == 2]
        self.assertGreater(len(page_2_sources), 0)

    def test_source_text_belongs_to_correct_page(self):
        """Source text returned matches the text on the reported page."""
        pdf_bytes = _make_multi_page_pdf(
            ["Page alpha content unique word AARDVARK.", "Page beta content unique word ZEBRA."]
        )
        self._upload(pdf_bytes, filename="pages.pdf")

        # Ask about ZEBRA -> should come from page 2.
        resp = self.client.post(
            "/api/ask-pdf",
            data=json.dumps({"question": "ZEBRA"}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data["match_found"])
        self.assertEqual(data["sources"][0]["page"], 2)
        self.assertIn("ZEBRA", data["sources"][0]["text"])

        # Ask about AARDVARK -> should come from page 1.
        resp = self.client.post(
            "/api/ask-pdf",
            data=json.dumps({"question": "AARDVARK"}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data["match_found"])
        self.assertEqual(data["sources"][0]["page"], 1)
        self.assertIn("AARDVARK", data["sources"][0]["text"])

    def test_repeated_uploads_page_data_isolation(self):
        """Page data from PDF A must not mix with PDF B after re-upload."""
        pdf_a = _make_multi_page_pdf(
            ["Page A1: machine learning content.", "Page A2: more ML content."]
        )
        pdf_b = _make_multi_page_pdf(
            ["Page B1: data science content.", "Page B2: more DS content."]
        )

        # Upload PDF A
        resp_a = self._upload(pdf_a, filename="doc_a.pdf")
        self.assertEqual(resp_a.status_code, 200)
        self.assertEqual(resp_a.get_json()["pages"], 2)

        # Upload PDF B (replaces A)
        resp_b = self._upload(pdf_b, filename="doc_b.pdf")
        self.assertEqual(resp_b.status_code, 200)
        self.assertEqual(resp_b.get_json()["pages"], 2)
        self.assertEqual(resp_b.get_json()["document"], "doc_b.pdf")

        # Ask about data science -> should only find page content from B.
        resp = self.client.post(
            "/api/ask-pdf",
            data=json.dumps({"question": "data science"}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data["match_found"])
        for s in data["sources"]:
            self.assertIn("data science", (s["text"] or "").lower())
            self.assertNotIn("machine learning", (s["text"] or "").lower())

        # Ask about machine learning -> should NOT find A's content (replaced by B).
        resp = self.client.post(
            "/api/ask-pdf",
            data=json.dumps({"question": "machine learning"}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 200)
        data_after = resp.get_json()
        self.assertFalse(data_after["match_found"])

    def test_summary_pdf_returns_verbatim_sentences_with_pages(self):
        """Summarize returns verbatim sentences tagged with correct page numbers."""
        pdf_bytes = _make_multi_page_pdf(
            [
                "Overfitting occurs when a model memorizes training data noise. "
                "Cross-validation estimates generalization error reliably.",
                "Regularization penalizes large weights to reduce model complexity. "
                "Dropout randomly zeros neurons during training.",
            ]
        )
        self._upload(pdf_bytes, filename="summary.pdf")

        resp = self.client.post(
            "/api/summary-pdf",
            data=json.dumps({"max_points": 4}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data["match_found"])
        self.assertIsNone(data["error"])
        self.assertGreater(data["points_count"], 0)
        self.assertGreaterEqual(len(data["points"]), 1)

        # Every point should be a verbatim sentence from the document.
        full_text = " ".join(
            ["Overfitting occurs when a model memorizes training data noise.",
             "Cross-validation estimates generalization error reliably.",
             "Regularization penalizes large weights to reduce model complexity.",
             "Dropout randomly zeros neurons during training."]
        )
        for p in data["points"]:
            self.assertIsInstance(p["text"], str)
            self.assertGreater(len(p["text"]), 0)
            self.assertIsInstance(p["page"], int)
            self.assertIn(p["page"], [1, 2])
            self.assertIsInstance(p["score"], (int, float))
            self.assertIn(p["text"], full_text)

        # Summary string should contain bullet points.
        self.assertIn("•", data["summary"])

    def test_summary_pdf_respects_max_points_cap(self):
        """max_points caps the number of summary points returned."""
        pdf_bytes = _make_multi_page_pdf(
            [
                "Alpha beta gamma delta epsilon zeta eta theta iota kappa.",
                "Lambda mu nu xi omicron pi rho sigma tau upsilon.",
            ]
        )
        self._upload(pdf_bytes, filename="cap.pdf")

        resp = self.client.post(
            "/api/summary-pdf",
            data=json.dumps({"max_points": 2}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data["match_found"])
        self.assertLessEqual(len(data["points"]), 2)

    def test_summary_pdf_clamps_max_points(self):
        """max_points above the cap (20) is clamped down."""
        pdf_bytes = _make_pdf("One two three four five six seven eight nine ten.")
        self._upload(pdf_bytes, filename="clamp.pdf")

        resp = self.client.post(
            "/api/summary-pdf",
            data=json.dumps({"max_points": 100}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data["match_found"])
        self.assertLessEqual(len(data["points"]), 20)

    def test_summary_pdf_without_upload_returns_409(self):
        """Summarize with no PDF uploaded returns 409."""
        resp = self.client.post(
            "/api/summary-pdf",
            data=json.dumps({"max_points": 5}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 409)
        data = resp.get_json()
        self.assertFalse(data["match_found"])
        self.assertIn("upload", (data.get("error") or "").lower())

    def test_summary_pdf_repeated_upload_isolation(self):
        """Summary after re-upload reflects only the latest PDF."""
        pdf_a = _make_pdf("Alpha beta gamma unique phrase AAAAA.")
        pdf_b = _make_pdf("Delta epsilon zeta unique phrase BBBBB.")

        self._upload(pdf_a, filename="doc_a.pdf")
        resp_a = self.client.post(
            "/api/summary-pdf",
            data=json.dumps({"max_points": 3}),
            content_type="application/json",
        )
        self.assertEqual(resp_a.status_code, 200)
        data_a = resp_a.get_json()
        self.assertTrue(data_a["match_found"])
        self.assertTrue(any("AAAAA" in p["text"] for p in data_a["points"]))

        self._upload(pdf_b, filename="doc_b.pdf")
        resp_b = self.client.post(
            "/api/summary-pdf",
            data=json.dumps({"max_points": 3}),
            content_type="application/json",
        )
        self.assertEqual(resp_b.status_code, 200)
        data_b = resp_b.get_json()
        self.assertTrue(data_b["match_found"])
        self.assertTrue(any("BBBBB" in p["text"] for p in data_b["points"]))
        self.assertFalse(any("AAAAA" in p["text"] for p in data_b["points"]))

    def test_summary_pdf_returns_download_fields(self):
        """Summarize response includes all fields needed to build a download file."""
        pdf_bytes = _make_multi_page_pdf(
            [
                "Overfitting occurs when a model memorizes training data noise. "
                "Cross-validation estimates generalization error reliably.",
                "Regularization penalizes large weights to reduce model complexity. "
                "Dropout randomly zeros neurons during training.",
            ]
        )
        self._upload(pdf_bytes, filename="summary.pdf")

        resp = self.client.post(
            "/api/summary-pdf",
            data=json.dumps({"max_points": 4}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data["match_found"])
        self.assertIsNone(data["error"])
        self.assertIsInstance(data["document"], str)
        self.assertGreater(len(data["document"]), 0)
        self.assertIsInstance(data["summary"], str)
        self.assertGreater(len(data["summary"]), 0)
        self.assertIsInstance(data["points"], list)
        self.assertGreater(len(data["points"]), 0)
        # Every point must carry the fields needed for download: text + page.
        for p in data["points"]:
            self.assertIn("text", p)
            self.assertIn("page", p)
            self.assertIn("score", p)
            self.assertIsInstance(p["text"], str)
            self.assertGreater(len(p["text"]), 0)
            self.assertIsInstance(p["page"], int)
            self.assertGreaterEqual(p["page"], 1)
            self.assertIsInstance(p["score"], (int, float))

    def test_summary_pdf_download_data_structure(self):
        """Points are structured with text and page for generating a .txt file."""
        pdf_bytes = _make_multi_page_pdf(
            [
                "Alpha beta gamma delta epsilon zeta eta theta iota kappa.",
                "Lambda mu nu xi omicron pi rho sigma tau upsilon.",
            ]
        )
        self._upload(pdf_bytes, filename="download_test.pdf")

        resp = self.client.post(
            "/api/summary-pdf",
            data=json.dumps({"max_points": 3}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data["match_found"])
        self.assertIsInstance(data["points"], list)
        # Build the same text a client would generate for download.
        lines = ["PDF Summary - " + data["document"], "================================", ""]
        for i, p in enumerate(data["points"]):
            page = " (page " + str(p["page"]) + ")" if p.get("page") is not None else ""
            lines.append(str(i + 1) + ". " + p["text"] + page)
        lines.append("")
        lines.append("Total points: " + str(len(data["points"])))
        download_text = "\n".join(lines)
        self.assertIn(data["document"], download_text)
        self.assertGreater(len(download_text), 0)
        # Verify every point's text appears in the generated download text.
        for p in data["points"]:
            self.assertIn(p["text"], download_text)
            self.assertIn("page", str(p))

    def test_clear_pdf_returns_200(self):
        """POST /api/clear-pdf returns 200 with success message."""
        pdf_bytes = _make_pdf("Machine learning models learn patterns from data.")
        self._upload(pdf_bytes, filename="clear_test.pdf")

        resp = self.client.post(
            "/api/clear-pdf",
            data=json.dumps({}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data.get("match_found", False))
        self.assertIsNone(data.get("error"))
        self.assertIsNone(data.get("document"))

    def test_clear_pdf_resets_index(self):
        """After clearing, the index is empty and old PDF data is gone."""
        pdf_bytes = _make_pdf("Machine learning models learn patterns from data.")
        self._upload(pdf_bytes, filename="old.pdf")

        resp = self.client.post(
            "/api/clear-pdf",
            data=json.dumps({}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 200)

        resp = self.client.post(
            "/api/ask-pdf",
            data=json.dumps({"question": "machine learning"}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 409)

        resp = self.client.post(
            "/api/search-pdf",
            data=json.dumps({"query": "machine learning"}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 409)

        resp = self.client.post(
            "/api/summary-pdf",
            data=json.dumps({"max_points": 3}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 409)

    def test_clear_then_upload_new_pdf(self):
        """Clear, then upload a new PDF; new data works and old data is gone."""
        pdf_a = _make_pdf("Alpha beta gamma unique phrase AAAAA.")
        self._upload(pdf_a, filename="doc_a.pdf")

        resp = self.client.post(
            "/api/clear-pdf",
            data=json.dumps({}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 200)

        pdf_b = _make_pdf("Delta epsilon zeta unique phrase BBBBB.")
        resp_b = self._upload(pdf_b, filename="doc_b.pdf")
        self.assertEqual(resp_b.status_code, 200)
        self.assertEqual(resp_b.get_json()["document"], "doc_b.pdf")

        resp = self.client.post(
            "/api/search-pdf",
            data=json.dumps({"query": "BBBBB"}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertGreater(data["count"], 0)

        resp = self.client.post(
            "/api/search-pdf",
            data=json.dumps({"query": "AAAAA"}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["count"], 0)

        resp = self.client.post(
            "/api/ask-pdf",
            data=json.dumps({"question": "BBBBB"}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data["match_found"])
        self.assertIn("BBBBB", (data["answer"] or ""))

        resp = self.client.post(
            "/api/ask-pdf",
            data=json.dumps({"question": "AAAAA"}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertFalse(data["match_found"])

    def test_clear_pdf_without_upload(self):
        """Clear with no PDF uploaded still returns 200 (idempotent)."""
        resp = self.client.post(
            "/api/clear-pdf",
            data=json.dumps({}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data.get("match_found", False))
        self.assertIsNone(data.get("error"))

    def test_clear_pdf_non_json_returns_415(self):
        """Clear with non-JSON content returns 415."""
        resp = self.client.post(
            "/api/clear-pdf",
            data="not json",
            content_type="text/plain",
        )
        self.assertEqual(resp.status_code, 415)


    def test_search_pdf_returns_matches_with_pages(self):
        """Search returns matching snippets with correct page numbers."""
        pdf_bytes = _make_multi_page_pdf(
            [
                "Overfitting occurs when a model memorizes training data noise. "
                "Cross-validation estimates generalization error reliably.",
                "Regularization penalizes large weights to reduce model complexity. "
                "Dropout randomly zeros neurons during training.",
            ]
        )
        self._upload(pdf_bytes, filename="search_test.pdf")

        resp = self.client.post(
            "/api/search-pdf",
            data=json.dumps({"query": "regularization"}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertIsInstance(data["matches"], list)
        self.assertGreater(data["count"], 0)
        self.assertEqual(data["query"], "regularization")
        # Every match should have a snippet and page number.
        for m in data["matches"]:
            self.assertIn("snippet", m)
            self.assertIn("page", m)
            self.assertIsInstance(m["snippet"], str)
            self.assertGreater(len(m["snippet"]), 0)
            self.assertIsInstance(m["page"], int)
            self.assertIn(m["page"], [1, 2])
        # The match for "regularization" should be on page 2.
        page_2_matches = [m for m in data["matches"] if m["page"] == 2]
        self.assertGreater(len(page_2_matches), 0)
        self.assertIn("regularization", page_2_matches[0]["snippet"].lower())

    def test_search_pdf_case_insensitive(self):
        """Search is case-insensitive."""
        pdf_bytes = _make_pdf("Machine Learning models learn patterns from data.")
        self._upload(pdf_bytes, filename="case_test.pdf")

        resp_lower = self.client.post(
            "/api/search-pdf",
            data=json.dumps({"query": "machine learning"}),
            content_type="application/json",
        )
        self.assertEqual(resp_lower.status_code, 200)
        data_lower = resp_lower.get_json()
        self.assertGreater(data_lower["count"], 0)

        resp_upper = self.client.post(
            "/api/search-pdf",
            data=json.dumps({"query": "MACHINE LEARNING"}),
            content_type="application/json",
        )
        self.assertEqual(resp_upper.status_code, 200)
        data_upper = resp_upper.get_json()
        self.assertEqual(data_lower["count"], data_upper["count"])

    def test_search_pdf_empty_query_rejected(self):
        """Empty search query returns HTTP 400."""
        pdf_bytes = _make_pdf("Hello world test document.")
        self._upload(pdf_bytes, filename="empty_query.pdf")

        resp = self.client.post(
            "/api/search-pdf",
            data=json.dumps({"query": ""}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 400)
        data = resp.get_json()
        self.assertIn("error", data)

        resp = self.client.post(
            "/api/search-pdf",
            data=json.dumps({"query": "   "}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 400)

    def test_search_pdf_no_results(self):
        """Search with no matches returns empty results and count 0."""
        pdf_bytes = _make_pdf("Alpha beta gamma delta epsilon.")
        self._upload(pdf_bytes, filename="no_match.pdf")

        resp = self.client.post(
            "/api/search-pdf",
            data=json.dumps({"query": "zzz qqq xxx"}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["count"], 0)
        self.assertEqual(data["matches"], [])
        self.assertEqual(data["query"], "zzz qqq xxx")

    def test_search_pdf_without_upload_returns_409(self):
        """Search with no PDF uploaded returns 409."""
        resp = self.client.post(
            "/api/search-pdf",
            data=json.dumps({"query": "machine learning"}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 409)
        data = resp.get_json()
        self.assertIn("error", data)
        self.assertIn("upload", (data.get("error") or "").lower())

    def test_search_pdf_reuses_uploaded_data(self):
        """Search works on already-uploaded PDF without re-uploading."""
        pdf_bytes = _make_multi_page_pdf(
            [
                "Page one: unique search term ALPHASEARCH.",
                "Page two: unique search term BETASEARCH.",
            ]
        )
        self._upload(pdf_bytes, filename="reuse_test.pdf")

        # Search for term on page 1
        resp = self.client.post(
            "/api/search-pdf",
            data=json.dumps({"query": "ALPHASEARCH"}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertGreater(data["count"], 0)
        self.assertTrue(any("ALPHASEARCH" in m["snippet"] for m in data["matches"]))

        # Search for term on page 2
        resp = self.client.post(
            "/api/search-pdf",
            data=json.dumps({"query": "BETASEARCH"}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertGreater(data["count"], 0)
        self.assertTrue(any("BETASEARCH" in m["snippet"] for m in data["matches"]))


class TfidfRetrievalTests(unittest.TestCase):
    """Tests for local TF-IDF retrieval and extractive PDF Q&A."""

    def setUp(self):
        self.index = RagIndex()
        self.addCleanup(self.index.clear)

    def test_add_document_builds_tfidf_vectors(self):
        count = self.index.add_document(
            "Overfitting occurs when a model learns training data noise. "
            "Cross-validation helps estimate generalization error."
        )
        self.assertGreater(count, 0)
        self.assertIsNotNone(self.index.embeddings)
        self.assertEqual(len(self.index.chunks), count)
        self.assertEqual(self.index.embeddings.shape[0], count)

    def test_retrieval_returns_relevant_chunk(self):
        self.index.add_document(
            "Overfitting occurs when a model learns training data noise and fails "
            "to generalize on unseen data."
        )
        results = self.index.retrieve("overfitting generalization", top_k=1)
        self.assertEqual(len(results), 1)
        chunk, score, page = results[0]
        self.assertIn("overfitting", chunk.lower())
        self.assertEqual(page, 1)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)

    def test_extractive_answer_returns_chunk_text(self):
        self.index.add_document(
            "Pandas provides DataFrame objects for data manipulation. "
            "Use dropna to remove missing values and fillna to replace them."
        )
        result = self.index.answer("how to handle missing values in pandas")
        self.assertTrue(result["match_found"])
        self.assertGreater(len(result["answer"]), 0)
        self.assertIsInstance(result["sources"], list)
        self.assertGreater(len(result["sources"]), 0)
        answer_lower = result["answer"].lower()
        self.assertIn("dropna", answer_lower) or self.assertIn("fillna", answer_lower)
        self.assertIsNone(result["error"])

    def test_unrelated_question_returns_no_match(self):
        self.index.add_document("Machine learning models learn patterns from data.")
        result = self.index.answer("xyz qqq zzz unrelated nonsense")
        self.assertFalse(result["match_found"])
        self.assertIn("not found", result["answer"].lower())
        self.assertEqual(result["sources"], [])
        self.assertIsNone(result["error"])

    def test_cosine_similarity_in_unit_range(self):
        self.index.add_document("Alpha beta gamma delta epsilon.")
        results = self.index.retrieve("alpha beta", top_k=1)
        _, score, _page = results[0]
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)

    def test_empty_document_raises(self):
        with self.assertRaises(RagError):
            self.index.add_document("")

    def test_no_document_indexed_returns_not_ready(self):
        result = self.index.answer("anything")
        self.assertFalse(result["match_found"])
        self.assertIn("No uploaded document", result["answer"])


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


class TestPdfAnalytics(unittest.TestCase):
    def setUp(self):
        app.testing = True
        self.client = app.test_client()
        app_module.rag_index = RagIndex()
        self.addCleanup(app_module.rag_index.clear)

    def _upload(self, pdf_bytes, filename="test.pdf"):
        data = {"pdf": (io.BytesIO(pdf_bytes), filename)}
        return self.client.post(
            "/api/upload-pdf",
            data=data,
            content_type="multipart/form-data",
        )

    def test_pdf_analytics_returns_correct_counts(self):
        text = "Machine learning models learn patterns from data. Data science uses data."
        pdf_bytes = _make_pdf(text)
        self._upload(pdf_bytes, filename="a.pdf")
        resp = self.client.post(
            "/api/pdf-analytics",
            data=json.dumps({}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertIsNone(data.get("error"))
        self.assertGreaterEqual(data["pages"], 1)
        self.assertGreater(data["words"], 0)
        self.assertGreater(data["characters"], 0)
        self.assertGreaterEqual(data["avg_words_per_page"], 0.0)

    def test_pdf_analytics_top_words(self):
        text = "apple banana apple cherry apple banana"
        pdf_bytes = _make_pdf(text)
        self._upload(pdf_bytes, filename="b.pdf")
        resp = self.client.post(
            "/api/pdf-analytics",
            data=json.dumps({}),
            content_type="application/json",
        )
        data = resp.get_json()
        self.assertEqual(resp.status_code, 200)
        top = data["top_words"]
        self.assertLessEqual(len(top), 10)
        words = [w["word"] for w in top]
        self.assertIn("apple", words)
        # apple count should be highest
        apple_entry = next(w for w in top if w["word"] == "apple")
        self.assertEqual(apple_entry["count"], 3)

    def test_pdf_analytics_without_upload_returns_409(self):
        # Ensure cleared state
        self.client.post("/api/clear-pdf", data=json.dumps({}), content_type="application/json")
        resp = self.client.post(
            "/api/pdf-analytics",
            data=json.dumps({}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 409)
        data = resp.get_json()
        self.assertIsNotNone(data.get("error"))

    def test_pdf_analytics_clears_on_clear(self):
        text = "Machine learning models learn patterns from data."
        pdf_bytes = _make_pdf(text)
        self._upload(pdf_bytes, filename="c.pdf")
        self.client.post("/api/clear-pdf", data=json.dumps({}), content_type="application/json")
        resp = self.client.post(
            "/api/pdf-analytics",
            data=json.dumps({}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 409)

    def test_pdf_analytics_updates_on_new_upload(self):
        pdf_bytes1 = _make_pdf("alpha beta gamma")
        self._upload(pdf_bytes1, filename="d1.pdf")
        resp1 = self.client.post(
            "/api/pdf-analytics",
            data=json.dumps({}),
            content_type="application/json",
        )
        data1 = resp1.get_json()

        self.client.post("/api/clear-pdf", data=json.dumps({}), content_type="application/json")

        pdf_bytes2 = _make_pdf("delta epsilon zeta")
        self._upload(pdf_bytes2, filename="d2.pdf")
        resp2 = self.client.post(
            "/api/pdf-analytics",
            data=json.dumps({}),
            content_type="application/json",
        )
        data2 = resp2.get_json()
        self.assertEqual(resp2.status_code, 200)
        # top words should differ
        words1 = [w["word"] for w in data1["top_words"]]
        words2 = [w["word"] for w in data2["top_words"]]
        self.assertNotEqual(words1, words2)


class TestPdfQuiz(unittest.TestCase):
    def setUp(self):
        app.testing = True
        self.client = app.test_client()
        app_module.rag_index = RagIndex()
        self.addCleanup(app_module.rag_index.clear)

    def _upload(self, pdf_bytes, filename="doc.pdf"):
        return self.client.post(
            "/api/upload-pdf",
            data={"pdf": (io.BytesIO(pdf_bytes), filename)},
            content_type="multipart/form-data",
        )

    def test_quiz_success(self):
        text = "Machine learning is a subset of artificial intelligence systems. Supervised learning uses labeled training data for models. Unsupervised learning finds hidden patterns in datasets. Reinforcement learning uses reward signals for agents. Deep learning uses neural networks for representation. "
        self._upload(_make_pdf(text))
        resp = self.client.post(
            "/api/generate-quiz",
            data=json.dumps({"num_questions": 3}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertIsNone(data.get("error"))
        self.assertGreaterEqual(data["count"], 3)
        self.assertEqual(len(data["questions"]), data["count"])

    def test_quiz_four_options(self):
        text = "Machine learning is a subset of artificial intelligence systems. Supervised learning uses labeled training data for models. Unsupervised learning finds hidden patterns in datasets. Reinforcement learning uses reward signals for agents. Deep learning uses neural networks for representation. "
        self._upload(_make_pdf(text))
        resp = self.client.post(
            "/api/generate-quiz",
            data=json.dumps({"num_questions": 3}),
            content_type="application/json",
        )
        data = resp.get_json()
        for q in data["questions"]:
            self.assertEqual(len(q["options"]), 4)

    def test_quiz_valid_correct_index(self):
        text = "Machine learning is a subset of artificial intelligence systems. Supervised learning uses labeled training data for models. Unsupervised learning finds hidden patterns in datasets. Reinforcement learning uses reward signals for agents. Deep learning uses neural networks for representation. "
        self._upload(_make_pdf(text))
        resp = self.client.post(
            "/api/generate-quiz",
            data=json.dumps({"num_questions": 3}),
            content_type="application/json",
        )
        data = resp.get_json()
        for q in data["questions"]:
            self.assertIn(q["correct_index"], range(4))

    def test_quiz_unique_options(self):
        text = "Machine learning is a subset of artificial intelligence systems. Supervised learning uses labeled training data for models. Unsupervised learning finds hidden patterns in datasets. Reinforcement learning uses reward signals for agents. Deep learning uses neural networks for representation. "
        self._upload(_make_pdf(text))
        resp = self.client.post(
            "/api/generate-quiz",
            data=json.dumps({"num_questions": 3}),
            content_type="application/json",
        )
        data = resp.get_json()
        for q in data["questions"]:
            self.assertEqual(len(set(q["options"])), 4)

    def test_quiz_insufficient_content(self):
        self._upload(_make_pdf("Hi."))
        resp = self.client.post(
            "/api/generate-quiz",
            data=json.dumps({"num_questions": 5}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 422)
        data = resp.get_json()
        self.assertIsNotNone(data.get("error"))

    def test_quiz_no_upload_returns_409(self):
        app_module.rag_index.clear()
        resp = self.client.post(
            "/api/generate-quiz",
            data=json.dumps({"num_questions": 5}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 409)

    def test_quiz_invalid_count(self):
        text = "Machine learning is a subset of artificial intelligence systems. Supervised learning uses labeled training data for models. Unsupervised learning finds hidden patterns in datasets. Reinforcement learning uses reward signals for agents. Deep learning uses neural networks for representation. "
        self._upload(_make_pdf(text))
        resp = self.client.post(
            "/api/generate-quiz",
            data=json.dumps({"num_questions": "abc"}),
            content_type="application/json",
        )
        # Should not crash; defaults or 400
        self.assertIn(resp.status_code, (200, 400))

    def test_quiz_max_count(self):
        text = "Machine learning is a subset of artificial intelligence systems. Supervised learning uses labeled training data for models. Unsupervised learning finds hidden patterns in datasets. Reinforcement learning uses reward signals for agents. Deep learning uses neural networks for representation. " * 2
        self._upload(_make_pdf(text))
        resp = self.client.post(
            "/api/generate-quiz",
            data=json.dumps({"num_questions": 100}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertLessEqual(data["count"], 10)

    def test_quiz_clear_unaffected(self):
        text = "Machine learning is a subset of artificial intelligence systems. Supervised learning uses labeled training data for models. Unsupervised learning finds hidden patterns in datasets. Reinforcement learning uses reward signals for agents. Deep learning uses neural networks for representation. "
        self._upload(_make_pdf(text))
        self.client.post("/api/clear-pdf", data=json.dumps({}), content_type="application/json")
        resp = self.client.post(
            "/api/generate-quiz",
            data=json.dumps({"num_questions": 3}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 409)


if __name__ == "__main__":
    unittest.main()

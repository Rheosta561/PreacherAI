"""Unit tests for the ingestion pipeline document loader."""

import os
import sys
import tempfile
import unittest
from unittest.mock import patch, MagicMock

from app.ingestion.document_loader import (
    DocumentLoader,
    LoadedDocument,
    LoadResult,
)


class TestDocumentLoaderRouting(unittest.TestCase):
    def setUp(self):
        self.loader = DocumentLoader()

    def test_empty_source_returns_error(self):
        result = self.loader.load("")
        self.assertFalse(result.ok)
        self.assertIsNotNone(result.error)

    def test_none_source_returns_error(self):
        result = self.loader.load(None)
        self.assertFalse(result.ok)

    def test_unsupported_source_returns_error(self):
        result = self.loader.load("/some/path/to/file.txt")
        self.assertFalse(result.ok)
        self.assertIn("Unsupported source", result.error)

    def test_nonexistent_pdf_path_returns_error(self):
        result = self.loader.load("/nonexistent/document.pdf")
        self.assertFalse(result.ok)


class TestWebArticleLoading(unittest.TestCase):
    def setUp(self):
        self.loader = DocumentLoader()

    @patch("app.ingestion.document_loader.requests.get")
    def test_successful_article_load(self, mock_get):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.headers = {"Content-Type": "text/html; charset=utf-8"}
        mock_response.text = (
            "<html><head><title>Bench Press Guide</title></head>"
            "<body><article><h1>Bench Press</h1>"
            "<p>The bench press targets the chest, shoulders and triceps.</p>"
            "<li>Equipment: barbell</li></article></body></html>"
        )
        mock_get.return_value = mock_response

        result = self.loader.load("https://example.com/bench-press")
        self.assertTrue(result.ok, result.error)
        doc = result.document
        self.assertIsInstance(doc, LoadedDocument)
        self.assertEqual(doc.source_type, "web")
        self.assertEqual(doc.title, "Bench Press Guide")
        self.assertIn("bench press", doc.text.lower())
        self.assertIn("chest", doc.text.lower())
        self.assertIsNotNone(doc.metadata.get("status_code"))

    @patch("app.ingestion.document_loader.requests.get")
    def test_http_failure_returns_error(self, mock_get):
        mock_response = MagicMock()
        mock_response.status_code = 404
        mock_get.return_value = mock_response

        result = self.loader.load("https://example.com/missing")
        self.assertFalse(result.ok)
        self.assertIn("404", result.error)

    @patch("app.ingestion.document_loader.requests.get")
    def test_connection_error_returns_error(self, mock_get):
        import requests
        mock_get.side_effect = requests.RequestException("DNS failure")

        result = self.loader.load("https://nonexistent.invalid/article")
        self.assertFalse(result.ok)
        self.assertIn("Failed to fetch", result.error)

    @patch("app.ingestion.document_loader.requests.get")
    def test_non_html_rejected(self, mock_get):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.headers = {"Content-Type": "application/pdf"}
        mock_response.text = "%PDF-1.4 fake"
        mock_get.return_value = mock_response

        result = self.loader.load("https://example.com/doc.pdf")
        self.assertFalse(result.ok)
        self.assertIn("not HTML", result.error)

    @patch("app.ingestion.document_loader.requests.get")
    def test_empty_content_rejected(self, mock_get):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.headers = {"Content-Type": "text/html"}
        mock_response.text = ""
        mock_get.return_value = mock_response

        result = self.loader.load("https://example.com/empty")
        self.assertFalse(result.ok)


class TestPdfLoadingGraceful(unittest.TestCase):
    def setUp(self):
        self.loader = DocumentLoader()
        self._tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
        self._tmp.close()
        self.pdf_path = self._tmp.name

    def tearDown(self):
        try:
            os.unlink(self.pdf_path)
        except OSError:
            pass

    def test_pypdf_not_installed_returns_graceful_error(self):
        """Simulate pypdf being unavailable; loader must degrade gracefully.

        The test does not depend on whether pypdf happens to be installed in
        the environment: it explicitly removes pypdf from sys.modules so the
        import inside ``_load_pdf`` raises ImportError.
        """
        with patch.dict(sys.modules, {"pypdf": None}):
            result = self.loader.load(self.pdf_path)
            self.assertFalse(result.ok)
            self.assertIn("pypdf", result.error)
            self.assertIn("Install it", result.error)

    def test_invalid_pdf_returns_graceful_error_when_pypdf_available(self):
        """When pypdf is installed, an unreadable/empty PDF reports a parse error."""
        result = self.loader.load(self.pdf_path)
        # The temp file is empty; pypdf should fail to read it and report a
        # graceful error rather than raising.
        self.assertFalse(result.ok)
        self.assertIn("Unable to read PDF", result.error)


if __name__ == "__main__":
    unittest.main()

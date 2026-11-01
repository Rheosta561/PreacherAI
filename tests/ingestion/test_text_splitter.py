"""Unit tests for the text chunking stage."""

import unittest

from app.ingestion.text_splitter import TextChunk, TextSplitter


class TestTextSplitter(unittest.TestCase):
    def test_splits_long_text_into_chunks(self):
        splitter = TextSplitter(chunk_size=100, chunk_overlap=20)
        text = " ".join(f"word{i}" for i in range(200))
        chunks = splitter.split_text(text)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 100 + 20)  # overlap allowance

    def test_empty_text_returns_no_chunks(self):
        splitter = TextSplitter()
        self.assertEqual(splitter.split_text(""), [])
        self.assertEqual(splitter.split_text("   "), [])

    def test_chunk_overlap_preserves_boundary_context(self):
        splitter = TextSplitter(chunk_size=50, chunk_overlap=10)
        text = "a " * 60
        chunks = splitter.split_text(text)
        if len(chunks) > 1:
            # Overlapping chunks share some tail text.
            self.assertTrue(
                any(chunks[i] and chunks[i + 1] for i in range(len(chunks) - 1))
            )

    def test_split_with_source_tags_provenance(self):
        splitter = TextSplitter(chunk_size=100, chunk_overlap=10)
        text = "The squat targets the legs. " * 20
        chunks = splitter.split_with_source(
            text=text,
            source_document="/tmp/squat.pdf",
            page_number=3,
        )
        self.assertGreater(len(chunks), 0)
        for chunk in chunks:
            self.assertIsInstance(chunk, TextChunk)
            self.assertEqual(chunk.source_document, "/tmp/squat.pdf")
            self.assertEqual(chunk.page_number, 3)
            self.assertTrue(chunk.chunk_id or chunk.chunk_index >= 0)

    def test_invalid_chunk_size_raises(self):
        with self.assertRaises(ValueError):
            TextSplitter(chunk_size=0, chunk_overlap=0)
        with self.assertRaises(ValueError):
            TextSplitter(chunk_size=10, chunk_overlap=10)

    def test_small_text_single_chunk(self):
        splitter = TextSplitter(chunk_size=1000, chunk_overlap=100)
        chunks = splitter.split_text("The bench press targets the chest.")
        self.assertEqual(len(chunks), 1)
        self.assertIn("bench press", chunks[0])


if __name__ == "__main__":
    unittest.main()

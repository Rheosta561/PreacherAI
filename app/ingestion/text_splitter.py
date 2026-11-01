"""Text chunking stage of the ingestion pipeline.

Splits cleaned document text into overlapping chunks suitable for LLM-based
graph extraction. Each chunk carries a stable ``chunk_id`` and the source
metadata needed to preserve provenance through the rest of the pipeline.

No third-party dependencies: a small recursive character splitter is implemented
in pure Python.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter as _LCSplitter  # type: ignore

    _HAS_LC_SPLITTER = True
except ImportError:  # pragma: no cover - optional dependency
    _LCSplitter = None  # type: ignore[assignment]
    _HAS_LC_SPLITTER = False

# Default separators, in order of preference, mirroring LangChain's recursive
# character splitter but implemented without external dependencies.
_DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", " ", ""]


@dataclass
class TextChunk:
    """A single chunk of document text.

    Attributes:
        chunk_id: Stable identifier for the chunk within its source document.
        text: The chunk text.
        source_document: The source document identifier (file path or URL).
        chunk_index: Zero-based index of this chunk within the document.
        page_number: Page number the chunk primarily belongs to (PDF only).
        metadata: Additional chunk-level metadata.
    """

    chunk_id: str
    text: str
    source_document: str
    chunk_index: int
    page_number: Optional[int] = None
    metadata: Optional[dict] = None


class TextSplitter:
    """Recursively splits text into overlapping chunks.

    Uses LangChain's :class:`~langchain_text_splitters.RecursiveCharacterTextSplitter`
    when installed, otherwise falls back to a pure-Python implementation.

    Splits on the largest separator that keeps chunks under ``chunk_size``,
    falling back to smaller separators and finally to a hard character split.
    Adjacent chunks overlap by ``chunk_overlap`` characters to avoid cutting
    entities or relationships across a chunk boundary.
    """

    def __init__(
        self,
        chunk_size: int = 1200,
        chunk_overlap: int = 200,
        separators: Optional[list[str]] = None,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size.")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or list(_DEFAULT_SEPARATORS)
        self._lc_splitter = None
        if _HAS_LC_SPLITTER:
            self._lc_splitter = _LCSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                separators=self.separators,
            )

    def split_text(self, text: str) -> list[str]:
        """Split ``text`` into chunks without any metadata."""
        if self._lc_splitter is not None:
            return self._lc_splitter.split_text(text)
        return [chunk.text for chunk in self.split_documents([text])]

    def split_documents(self, texts: list[str]) -> list[TextChunk]:
        """Split a list of raw texts into :class:`TextChunk` instances.

        Each input text is treated as a separate document (chunk_index
        restarts per document). Callers are expected to wrap results with the
        appropriate source/provenance metadata via :meth:`split_with_source`.
        """
        if self._lc_splitter is not None:
            # LangChain splitter works on strings; map back to TextChunks.
            chunks: list[TextChunk] = []
            index = 0
            for text in texts:
                for piece in self._lc_splitter.split_text(text):
                    chunks.append(
                        TextChunk(
                            chunk_id="",
                            text=piece,
                            source_document="",
                            chunk_index=index,
                        )
                    )
                    index += 1
            return chunks

        chunks: list[TextChunk] = []
        for text in texts:
            chunks.extend(self._split_single(text))
        return chunks

    def split_with_source(
        self,
        text: str,
        source_document: str,
        start_index: int = 0,
        page_number: Optional[int] = None,
    ) -> list[TextChunk]:
        """Split ``text`` into chunks tagged with source provenance.

        Arguments:
            text: Document text to split.
            source_document: Source identifier (file path or URL).
            start_index: Starting chunk index (useful when a document is split
                across multiple calls).
            page_number: Page number the text belongs to (PDF only).
        """
        chunks = self._split_single(text)
        for offset, chunk in enumerate(chunks):
            chunk.source_document = source_document
            chunk.chunk_index = start_index + offset
            chunk.chunk_id = f"{source_document}#{chunk.chunk_index}"
            chunk.page_number = page_number
            chunk.metadata = chunk.metadata or {}
            chunk.metadata["page_number"] = page_number
        return chunks

    # ------------------------------------------------------------------ internals

    def _split_single(self, text: str) -> list[TextChunk]:
        if not text:
            return []

        separator = self._select_separator(text)
        if separator == "":
            # Hard character split as last resort.
            raw_chunks = self._hard_split(text)
        else:
            raw_chunks = self._split_by_separator(text, separator)

        # Merge small chunks and apply overlap.
        return self._merge_and_overlap(raw_chunks)

    def _select_separator(self, text: str) -> str:
        for separator in self.separators:
            if separator == "":
                return ""
            if separator in text:
                return separator
        return ""

    @staticmethod
    def _split_by_separator(text: str, separator: str) -> list[str]:
        if not separator:
            return [text]
        parts = text.split(separator)
        # Re-attach the separator to all but the last part so boundaries are
        # preserved rather than lost.
        if len(parts) == 1:
            return parts
        attached = [part + separator for part in parts[:-1]] + [parts[-1]]
        return attached

    @staticmethod
    def _hard_split(text: str) -> list[str]:
        """Split purely by character count, preserving word boundaries where possible."""
        chunks: list[str] = []
        start = 0
        n = len(text)
        while start < n:
            end = min(start + 1200, n)
            if end < n:
                # Try to break at the last space before the limit.
                space = text.rfind(" ", start, end)
                if space > start:
                    end = space
            chunks.append(text[start:end].strip())
            start = end
        return [c for c in chunks if c]

    def _merge_and_overlap(self, raw_chunks: list[str]) -> list[TextChunk]:
        """Combine raw splits into chunks of target size, then add overlap."""
        merged: list[str] = []
        current = ""

        for piece in raw_chunks:
            piece = piece.strip()
            if not piece:
                continue
            if not current:
                current = piece
            elif len(current) + 1 + len(piece) <= self.chunk_size:
                current = current + " " + piece
            else:
                merged.append(current)
                current = piece
        if current:
            merged.append(current)

        if not merged:
            return []

        # Apply overlap: each chunk (except the first) begins with the tail of
        # the previous chunk so context is not lost at boundaries.
        chunks: list[TextChunk] = []
        previous_tail = ""
        for index, chunk_text in enumerate(merged):
            if previous_tail and index > 0:
                chunk_text = previous_tail + " " + chunk_text
            chunk_text = chunk_text.strip()
            chunks.append(
                TextChunk(
                    chunk_id="",  # assigned by the caller/pipeline
                    text=chunk_text,
                    source_document="",
                    chunk_index=index,
                )
            )
            previous_tail = self._tail(merged[index], self.chunk_overlap)

        return chunks

    @staticmethod
    def _tail(text: str, n: int) -> str:
        if n <= 0 or not text:
            return ""
        return text[-n:].strip()


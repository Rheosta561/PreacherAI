"""Ingestion pipeline orchestration stage.

Wires the ingestion stages together:

    1. Document loading        (document_loader.DocumentLoader)
    2. Text extraction         (part of loading)
    3. Text cleaning             (pipeline._clean_text)
    4. Text chunking             (text_splitter.TextSplitter)
    5. LLM entity/rel extraction (graph_extractor.GraphExtractor)
    6. Validation/normalization (graph_validator.GraphValidator)
    7. Entity deduplication     (graph_validator + graph_persistence)
    8. Graph persistence        (graph_persistence.GraphPersistence)
    9. Ingestion reporting      (IngestionResult)

The pipeline is callable directly from Python and does not require an HTTP
endpoint. Documents are not ingested automatically at application startup.
"""

from __future__ import annotations

import logging
import re
import asyncio
import hashlib
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

from app.ingestion.document_loader import LoadedDocument, DocumentLoader, LoadResult
from app.ingestion.graph_extractor import ExtractedGraph, GraphExtractor
from app.ingestion.graph_persistence import GraphPersistence, PersistenceResult
from app.ingestion.graph_validator import GraphValidator, ValidatedGraph
from app.ingestion.text_splitter import TextChunk, TextSplitter

logger = logging.getLogger(__name__)

# Page marker injected by the PDF loader: ``[[PAGE N]]``.
_PAGE_MARKER_RE = re.compile(r"\n?\[\[PAGE (\d+)\]\](.*?)(?=\n?\[\[PAGE \d+\]\]|\Z)", re.DOTALL)


@dataclass
class IngestionResult:
    """Report of a single ingestion run."""

    source: str
    source_type: str
    title: str

    # Stage outcomes
    load_ok: bool = False
    load_error: Optional[str] = None
    page_count: Optional[int] = None
    text_free: bool = False

    chunk_count: int = 0
    extracted_entities: int = 0
    extracted_relationships: int = 0
    validated_entities: int = 0
    validated_relationships: int = 0
    rejected_entities: int = 0
    rejected_relationships: int = 0

    persisted_entities: int = 0
    persisted_relationships: int = 0
    provenance_edges: int = 0
    source_document_uid: Optional[str] = None
    source_key: Optional[str] = None

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def success(self) -> bool:
        return self.load_ok and not self.errors

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "source_type": self.source_type,
            "title": self.title,
            "success": self.success,
            "load_ok": self.load_ok,
            "load_error": self.load_error,
            "page_count": self.page_count,
            "text_free": self.text_free,
            "chunk_count": self.chunk_count,
            "extracted_entities": self.extracted_entities,
            "extracted_relationships": self.extracted_relationships,
            "validated_entities": self.validated_entities,
            "validated_relationships": self.validated_relationships,
            "rejected_entities": self.rejected_entities,
            "rejected_relationships": self.rejected_relationships,
            "persisted_entities": self.persisted_entities,
            "persisted_relationships": self.persisted_relationships,
            "provenance_edges": self.provenance_edges,
            "source_document_uid": self.source_document_uid,
            "source_key": self.source_key,
            "errors": self.errors,
            "warnings": self.warnings,
        }


class IngestionPipeline:
    """End-to-end ingestion pipeline for fitness knowledge documents."""

    def __init__(
        self,
        loader: Optional[DocumentLoader] = None,
        splitter: Optional[TextSplitter] = None,
        extractor: Optional[GraphExtractor] = None,
        validator: Optional[GraphValidator] = None,
        persistence: Optional[GraphPersistence] = None,
    ) -> None:
        self.loader = loader or DocumentLoader()
        self.splitter = splitter or TextSplitter()
        self.extractor = extractor or GraphExtractor()
        self.validator = validator or GraphValidator()
        self.persistence = persistence or GraphPersistence()

    def ingest(self, source: str) -> IngestionResult:
        """Run the full ingestion pipeline for ``source``.

        ``source`` is a local PDF file path or a publicly accessible article
        URL. Returns an :class:`IngestionResult` regardless of whether loading
        or extraction succeeded.
        """
        result = IngestionResult(source=source, source_type="", title="")

        # --- Stage 1: document loading (extraction) ---
        load_result = self.loader.load(source)
        if not load_result.ok or load_result.document is None:
            result.load_ok = False
            result.load_error = load_result.error or "Unknown load failure."
            result.source_type = "unknown"
            result.title = source
            result.errors.append(result.load_error)
            logger.error("Ingestion failed at loading for %s: %s", source, result.load_error)
            return result

        document = load_result.document
        result.load_ok = True
        result.source_type = document.source_type
        result.title = document.title
        result.page_count = document.page_count
        result.text_free = bool(document.metadata.get("text_free"))

        # --- Stage 3: text cleaning ---
        cleaned = self._clean_text(document.text)
        if not cleaned:
            result.load_ok = True
            result.errors.append(
                "Document contained no extractable text after cleaning."
            )
            logger.warning("No text to ingest for %s", source)
            return result

        # --- Stage 4: text chunking ---
        chunks = self._chunk_text(cleaned, document)
        result.chunk_count = len(chunks)
        logger.info("Loaded '%s': %d chunk(s).", source, len(chunks))

        # --- Stage 5: LLM extraction (per chunk), then merge ---
        merged = ExtractedGraph()
        for chunk in chunks:
            graph = self.extractor.extract(chunk.text)
            merged.entities.extend(graph.entities)
            merged.relationships.extend(graph.relationships)
            result.extracted_entities += len(graph.entities)
            result.extracted_relationships += len(graph.relationships)

        logger.info(
            "Extraction merged: %d entities, %d relationships across %d chunk(s).",
            len(merged.entities),
            len(merged.relationships),
            len(chunks),
        )

        # --- Stage 6: validation + normalization + cross-chunk dedup ---
        validated: ValidatedGraph = self.validator.validate(merged)
        result.validated_entities = len(validated.entities)
        result.validated_relationships = len(validated.relationships)
        result.rejected_entities = len(validated.rejected_entities)
        result.rejected_relationships = len(validated.rejected_relationships)
        for issue in validated.issues:
            if issue.severity == "error":
                result.errors.append(issue.message)
            else:
                result.warnings.append(issue.message)

        logger.info(
            "Validation kept %d entities, %d relationships (%d rejected).",
            result.validated_entities,
            result.validated_relationships,
            result.rejected_entities + result.rejected_relationships,
        )

        # --- Stages 7 & 8: persistence ---
        persistence_result: PersistenceResult = self.persistence.persist(
            validated, document
        )
        result.persisted_entities = persistence_result.entity_count
        result.persisted_relationships = persistence_result.relationship_count
        result.provenance_edges = persistence_result.provenance_edges
        result.source_document_uid = persistence_result.source_document_uid
        result.source_key = persistence_result.source_key
        result.errors.extend(persistence_result.errors)

        logger.info(
            "Ingestion complete for '%s': %d entities, %d relationships, "
            "%d provenance edges.",
            source,
            result.persisted_entities,
            result.persisted_relationships,
            result.provenance_edges,
        )
        return result

    async def aingest(self, source: str, *, max_concurrency: int = 4,
                      source_document_id: str | None = None) -> IngestionResult:
        """Async, bounded-concurrency ingestion suitable for API requests."""
        # PDF/text extraction and Neo4j persistence are blocking libraries; run
        # the existing deterministic stages off the event loop, then perform
        # independent chunk LLM calls concurrently.
        result = await asyncio.to_thread(self._prepare, source)
        document, chunks, early_result = result
        if early_result is not None:
            return early_result
        if source_document_id:
            document.source = source_document_id

        semaphore = asyncio.Semaphore(max(1, max_concurrency))

        async def extract(chunk: TextChunk) -> ExtractedGraph:
            async with semaphore:
                return await self.extractor.aextract(chunk.text)

        graphs: list[ExtractedGraph] = []
        batch_size = max(1, max_concurrency)
        for start in range(0, len(chunks), batch_size):
            graphs.extend(await asyncio.gather(
                *(extract(chunk) for chunk in chunks[start : start + batch_size])
            ))
        merged = ExtractedGraph(
            entities=[entity for graph in graphs for entity in graph.entities],
            relationships=[rel for graph in graphs for rel in graph.relationships],
        )
        result_obj = await asyncio.to_thread(self._finish, document, chunks, graphs, merged, early_result)
        return result_obj

    def ingest_sources(self, sources: list[str]) -> list[IngestionResult]:
        """Ingest multiple sources sequentially, returning one result per source.

        A failure on one source does not prevent the others from being ingested.
        """
        return [self.ingest(source) for source in sources]

    async def aingest_sources(
        self, sources: list[str], *, max_concurrency: int = 4
    ) -> list[IngestionResult]:
        """Ingest multiple sources asynchronously.

        Each source is ingested independently with bounded concurrency for chunk
        extraction. Results are returned in the same order as the input list.
        """
        results: list[IngestionResult] = []
        for source in sources:
            result = await self.aingest(source, max_concurrency=max_concurrency)
            results.append(result)
        return results

    def _prepare(self, source: str):
        result = IngestionResult(source=source, source_type="", title="")
        load_result = self.loader.load(source)
        if not load_result.ok or load_result.document is None:
            result.load_error = load_result.error or "Unknown load failure."
            result.source_type = "unknown"
            result.title = source
            result.errors.append(result.load_error)
            return None, [], result
        document = load_result.document
        result.load_ok = True
        result.source_type = document.source_type
        result.title = document.title
        result.page_count = document.page_count
        result.text_free = bool(document.metadata.get("text_free"))
        cleaned = self._clean_text(document.text)
        if not cleaned:
            result.errors.append("Document contained no extractable text after cleaning.")
            return document, [], result
        chunks = self._chunk_text(cleaned, document)
        result.chunk_count = len(chunks)
        return document, chunks, None

    def _finish(self, document, chunks, graphs, merged, _unused):
        result = IngestionResult(
            source=document.source, source_type=document.source_type, title=document.title,
            load_ok=True, page_count=document.page_count,
            text_free=bool(document.metadata.get("text_free")), chunk_count=len(chunks),
        )
        result.extracted_entities = sum(len(graph.entities) for graph in graphs)
        result.extracted_relationships = sum(len(graph.relationships) for graph in graphs)
        validated = self.validator.validate(merged)
        result.validated_entities = len(validated.entities)
        result.validated_relationships = len(validated.relationships)
        result.rejected_entities = len(validated.rejected_entities)
        result.rejected_relationships = len(validated.rejected_relationships)
        for issue in validated.issues:
            (result.errors if issue.severity == "error" else result.warnings).append(issue.message)
        persisted = self.persistence.persist(validated, document)
        result.persisted_entities = persisted.entity_count
        result.persisted_relationships = persisted.relationship_count
        result.provenance_edges = persisted.provenance_edges
        result.source_document_uid = persisted.source_document_uid
        result.source_key = persisted.source_key
        result.errors.extend(persisted.errors)
        return result

    # ------------------------------------------------------------------ internals

    @staticmethod
    def _clean_text(text: str) -> str:
        """Light cleaning: collapse excessive blank lines, keep structure."""
        if not text:
            return ""
        # Collapse 3+ consecutive newlines to two, trim trailing whitespace per
        # line, strip leading/trailing whitespace overall.
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = "\n".join(line.rstrip() for line in text.split("\n"))
        return text.strip()

    def _chunk_text(
        self, text: str, document: LoadedDocument
    ) -> list[TextChunk]:
        """Split text into chunks tagged with source provenance.

        For PDFs, text is first split by the ``[[PAGE N]]`` markers so each
        chunk is tagged with its page number. Web articles are chunked as a
        single document (no page information).
        """
        if document.source_type == "pdf":
            return self._chunk_pdf_pages(text, document)
        return self.splitter.split_with_source(
            text=text,
            source_document=document.source,
            page_number=None,
        )

    def _chunk_pdf_pages(
        self, text: str, document: LoadedDocument
    ) -> list[TextChunk]:
        """Split PDF text by page markers and chunk each page separately."""
        pages = _PAGE_MARKER_RE.findall(text)
        chunks: list[TextChunk] = []
        if pages:
            for page_number, page_text in pages:
                page_chunks = self.splitter.split_with_source(
                    text=page_text,
                    source_document=document.source,
                    start_index=len(chunks),
                    page_number=int(page_number),
                )
                chunks.extend(page_chunks)
        else:
            # No markers found (should not happen for a text-bearing PDF);
            # fall back to whole-document chunking.
            chunks = self.splitter.split_with_source(
                text=text,
                source_document=document.source,
                page_number=None,
            )
        return chunks


def ingest_source(source: str) -> IngestionResult:
    """Convenience wrapper: ingest a single source with a default pipeline."""
    return IngestionPipeline().ingest(source)


def ingest_sources(sources: list[str]) -> list[IngestionResult]:
    """Convenience wrapper: ingest multiple sources with a default pipeline.

    Each source is ingested independently and results are returned in the same
    order as the input list. A failure on one source does not stop the others.
    """
    return IngestionPipeline().ingest_sources(sources)


async def aingest_source(source: str) -> IngestionResult:
    """Async convenience wrapper with bounded parallel extraction."""
    from app.core.config import settings
    return await IngestionPipeline().aingest(
        source, max_concurrency=settings.INGESTION_MAX_CONCURRENCY
    )


async def aingest_sources(sources: list[str]) -> list[IngestionResult]:
    """Async convenience wrapper: ingest multiple sources in sequence.

    Each source is ingested independently with bounded concurrency for chunk
    extraction. Results are returned in the same order as the input list.
    """
    from app.core.config import settings
    pipeline = IngestionPipeline()
    return await pipeline.aingest_sources(
        sources, max_concurrency=settings.INGESTION_MAX_CONCURRENCY
    )


async def aingest_uploaded_pdf(filename: str, content: bytes) -> IngestionResult:
    """Persist upload temporarily, then ingest without exposing a local path API."""
    import tempfile
    suffix = Path(filename).suffix.lower() or ".pdf"
    source_id = f"upload:{hashlib.sha256(content).hexdigest()}"
    if suffix != ".pdf":
        return IngestionResult(source=filename, source_type="unknown", title=filename,
                               load_error="Only PDF uploads are supported.", errors=["Only PDF uploads are supported."])
    with tempfile.NamedTemporaryFile(prefix="preacherclan-", suffix=suffix) as uploaded:
        uploaded.write(content)
        uploaded.flush()
        pipeline = IngestionPipeline()
        from app.core.config import settings
        return await pipeline.aingest(
            uploaded.name,
            max_concurrency=settings.INGESTION_MAX_CONCURRENCY,
            source_document_id=source_id,
        )


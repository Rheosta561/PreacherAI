"""Ingestion API routes.

Provides REST endpoints for triggering the knowledge ingestion pipeline
from local PDF file paths or publicly accessible article URLs, both for a
single document and for many documents at once.

The ingestion pipeline depends on ``neomodel`` (Neo4j persistence). That import
is intentionally deferred inside each route handler so the chat service can
start and serve chat/health endpoints even when ``neomodel`` is not installed.
Calling an ingestion endpoint without ``neomodel`` returns a 503.
"""

import logging
from fastapi import APIRouter, HTTPException, UploadFile, File

from app.schemas.ingestion import (
    IngestMultiRequest,
    IngestMultiResponse,
    IngestRequest,
    IngestResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/ingest", tags=["Ingestion"])
MAX_UPLOAD_BYTES = 50 * 1024 * 1024


def _import_pipeline():
    """Import the ingestion pipeline lazily.

    ``neomodel`` is an optional heavy dependency; importing it at module load
    would prevent the chat service from starting when it is unavailable.
    """
    try:
        from app.ingestion.pipeline import (
            aingest_source,
            aingest_sources,
            aingest_uploaded_pdf,
        )
        return aingest_source, aingest_sources, aingest_uploaded_pdf
    except ImportError as exc:
        logger.error("Ingestion pipeline unavailable: %s", exc)
        return None, None, None


_aingest_source, _aingest_sources, _aingest_uploaded_pdf = _import_pipeline()


@router.post("", response_model=IngestResponse)
async def ingest_document(request: IngestRequest) -> IngestResponse:
    """Ingest a fitness knowledge document into the graph.

    Accepts a local PDF file path or a publicly accessible article URL.
    Runs the full ingestion pipeline: load, extract, clean, chunk, extract
    entities/relationships via the Groq LLM, validate against the ontology,
    persist to Neo4j with source provenance, and return an ingestion report.

    The pipeline never crashes on load or extraction failures; it returns a
    report with ``success=False`` and details in ``errors``/``warnings``.
    No authentication, paywall, or access-restriction bypass is attempted.
    Documents are not ingested automatically at startup; this endpoint must
    be called explicitly.
    """
    if _aingest_source is None:
        raise HTTPException(
            status_code=503,
            detail="Ingestion pipeline is not available (neomodel not installed).",
        )
    logger.info("Ingestion requested for source: %s", request.source)

    try:
        result = await _aingest_source(request.source)
    except Exception:
        logger.exception("Ingestion failed for source: %s", request.source)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to ingest source '{request.source}'.",
        )

    return IngestResponse.model_validate(result.to_dict())


@router.post("/batch", response_model=IngestMultiResponse)
async def ingest_multiple_documents(request: IngestMultiRequest) -> IngestMultiResponse:
    """Ingest multiple fitness knowledge documents into the graph.

    Accepts a list of local PDF file paths or publicly accessible article URLs.
    Each source is ingested independently; a failure on one source does not
    stop the others. Returns a per-source report plus aggregate counts.
    """
    if _aingest_sources is None:
        raise HTTPException(
            status_code=503,
            detail="Ingestion pipeline is not available (neomodel not installed).",
        )
    logger.info("Batch ingestion requested for %d source(s)", len(request.sources))

    try:
        results = await _aingest_sources(request.sources)
    except Exception:
        logger.exception("Batch ingestion failed")
        raise HTTPException(
            status_code=500,
            detail="Failed to ingest one or more sources.",
        )

    responses = [IngestResponse.model_validate(r.to_dict()) for r in results]
    succeeded = sum(1 for r in responses if r.success)
    return IngestMultiResponse(
        results=responses,
        total=len(responses),
        succeeded=succeeded,
        failed=len(responses) - succeeded,
    )


@router.post("/upload", response_model=IngestResponse)
async def ingest_pdf_upload(file: UploadFile = File(...)) -> IngestResponse:
    """Ingest a PDF sent by a client; the file is processed page by page."""
    if _aingest_uploaded_pdf is None:
        raise HTTPException(
            status_code=503,
            detail="Ingestion pipeline is not available (neomodel not installed).",
        )
    if file.content_type not in ("application/pdf", "application/octet-stream"):
        raise HTTPException(status_code=415, detail="Upload must be a PDF.")
    content = await file.read()
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="PDF upload exceeds 50 MB.")
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded PDF is empty.")
    try:
        result = await _aingest_uploaded_pdf(file.filename or "document.pdf", content)
    except Exception:
        logger.exception("PDF upload ingestion failed")
        raise HTTPException(status_code=500, detail="Failed to ingest uploaded PDF.")
    return IngestResponse.model_validate(result.to_dict())


"""Ingestion API routes.

Provides a REST endpoint for triggering the knowledge ingestion pipeline
from a local PDF file path or a publicly accessible article URL.
"""

import logging
from fastapi import APIRouter, HTTPException, UploadFile, File

from app.ingestion.pipeline import aingest_source, aingest_uploaded_pdf
from app.schemas.ingestion import IngestRequest, IngestResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/ingest", tags=["Ingestion"])
MAX_UPLOAD_BYTES = 50 * 1024 * 1024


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
    logger.info("Ingestion requested for source: %s", request.source)

    try:
        result = await aingest_source(request.source)
    except Exception:
        logger.exception("Ingestion failed for source: %s", request.source)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to ingest source '{request.source}'.",
        )

    return IngestResponse.model_validate(result.to_dict())


@router.post("/upload", response_model=IngestResponse)
async def ingest_pdf_upload(file: UploadFile = File(...)) -> IngestResponse:
    """Ingest a PDF sent by a client; the file is processed page by page."""
    if file.content_type not in ("application/pdf", "application/octet-stream"):
        raise HTTPException(status_code=415, detail="Upload must be a PDF.")
    content = await file.read()
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="PDF upload exceeds 50 MB.")
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded PDF is empty.")
    try:
        result = await aingest_uploaded_pdf(file.filename or "document.pdf", content)
    except Exception:
        logger.exception("PDF upload ingestion failed")
        raise HTTPException(status_code=500, detail="Failed to ingest uploaded PDF.")
    return IngestResponse.model_validate(result.to_dict())


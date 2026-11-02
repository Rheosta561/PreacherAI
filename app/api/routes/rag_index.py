"""Direct document upload and public web article indexing into the RAG store."""
import asyncio
import ipaddress
import logging
import socket
from urllib.parse import urlparse

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.core.config import settings
from app.schemas.rag import RagIndexResponse, RagWebIndexRequest
from app.services.rag_service import (
    get_index_status,
    index_configured_pdfs,
    index_pdf_upload,
    index_web_article,
)

router = APIRouter(prefix="/api/v1/rag/index", tags=["RAG Index"])
MAX_PDF_UPLOAD_BYTES = 50 * 1024 * 1024
logger = logging.getLogger(__name__)


def _is_pinecone_setup_error(exc: Exception) -> bool:
    message = str(exc)
    return (
        ("Pinecone index '" in message and "was not found." in message)
        or "requires the documents api" in message.lower()
    )


@router.get("/status")
async def rag_index_status() -> dict:
    """Report Pinecone configuration and namespace readiness without secrets."""
    return await asyncio.to_thread(get_index_status)


@router.post("/configured-pdfs")
async def index_configured_pdf_files() -> dict:
    """Index the PDF file or PDF directory configured in ``RAG_PDF_PATH``."""
    logger.info("Configured PDF indexing request path=%s", settings.RAG_PDF_PATH)
    try:
        result = await asyncio.to_thread(index_configured_pdfs)
    except (ValueError, FileNotFoundError) as exc:
        logger.warning("Configured PDF indexing rejected: %s", exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        if _is_pinecone_setup_error(exc):
            logger.warning("Configured PDF indexing unavailable: %s", exc)
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        logger.exception("Configured PDF indexing failed")
        raise HTTPException(status_code=502, detail=f"Configured PDF indexing failed: {exc}") from exc
    logger.info(
        "Configured PDF indexing complete files=%d chunks=%d",
        result["files_indexed"],
        result["chunks_indexed"],
    )
    return result


def _require_public_url(url: str) -> None:
    host = urlparse(url).hostname
    if not host:
        raise HTTPException(status_code=422, detail="URL must include a hostname")
    try:
        addresses = {ipaddress.ip_address(host)}
    except ValueError:
        try:
            addresses = {ipaddress.ip_address(item[4][0]) for item in socket.getaddrinfo(host, None)}
        except socket.gaierror as exc:
            raise HTTPException(status_code=422, detail="Could not resolve URL hostname") from exc
    if any(not address.is_global for address in addresses):
        raise HTTPException(status_code=422, detail="URL must resolve to a public host")


@router.post("/pdf", response_model=RagIndexResponse)
async def index_pdf(file: UploadFile = File(...)) -> RagIndexResponse:
    filename = file.filename or "document.pdf"
    if file.content_type not in ("application/pdf", "application/octet-stream"):
        raise HTTPException(status_code=415, detail="Upload must be a PDF")
    content = await file.read(MAX_PDF_UPLOAD_BYTES + 1)
    if len(content) > MAX_PDF_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="PDF upload exceeds 50 MB")
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded PDF is empty")
    logger.info("RAG PDF indexing request filename=%s bytes=%d", filename, len(content))
    try:
        result = await asyncio.to_thread(index_pdf_upload, content, filename)
    except (ValueError, FileNotFoundError) as exc:
        logger.warning("RAG PDF rejected filename=%s reason=%s", filename, exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        if _is_pinecone_setup_error(exc):
            logger.warning("RAG PDF indexing unavailable filename=%s: %s", filename, exc)
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        logger.exception("RAG PDF indexing failed filename=%s", filename)
        raise HTTPException(status_code=502, detail=f"PDF indexing failed: {exc}") from exc
    logger.info(
        "RAG PDF indexing complete filename=%s chunks_indexed=%d already_indexed=%s",
        filename,
        result.get("chunks_indexed", 0),
        result.get("already_indexed", False),
    )
    return RagIndexResponse(**result)


@router.post("/web", response_model=RagIndexResponse)
async def index_web(request: RagWebIndexRequest) -> RagIndexResponse:
    url = str(request.url)
    _require_public_url(url)
    logger.info("RAG web indexing request url=%s", url)
    try:
        result = await asyncio.to_thread(index_web_article, url)
    except (ValueError, FileNotFoundError) as exc:
        logger.warning("RAG web article rejected url=%s reason=%s", url, exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        if _is_pinecone_setup_error(exc):
            logger.warning("RAG web indexing unavailable: %s", exc)
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        logger.exception("RAG web indexing failed url=%s", url)
        raise HTTPException(status_code=502, detail=f"Web article indexing failed: {exc}") from exc
    logger.info(
        "RAG web indexing complete url=%s chunks_indexed=%d already_indexed=%s",
        url,
        result.get("chunks_indexed", 0),
        result.get("already_indexed", False),
    )
    return RagIndexResponse(**result)


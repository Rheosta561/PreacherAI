"""Direct document upload and public web article indexing into the RAG store."""
import asyncio
import ipaddress
import socket
from urllib.parse import urlparse

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.schemas.rag import RagIndexResponse, RagWebIndexRequest
from app.services.rag_service import index_pdf_upload, index_web_article

router = APIRouter(prefix="/api/v1/rag/index", tags=["RAG Index"])
MAX_PDF_UPLOAD_BYTES = 50 * 1024 * 1024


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
    if file.content_type not in ("application/pdf", "application/octet-stream"):
        raise HTTPException(status_code=415, detail="Upload must be a PDF")
    content = await file.read(MAX_PDF_UPLOAD_BYTES + 1)
    if len(content) > MAX_PDF_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="PDF upload exceeds 50 MB")
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded PDF is empty")
    try:
        result = await asyncio.to_thread(index_pdf_upload, content, file.filename or "document.pdf")
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"PDF indexing failed: {exc}") from exc
    return RagIndexResponse(**result)


@router.post("/web", response_model=RagIndexResponse)
async def index_web(request: RagWebIndexRequest) -> RagIndexResponse:
    url = str(request.url)
    _require_public_url(url)
    try:
        result = await asyncio.to_thread(index_web_article, url)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Web article indexing failed: {exc}") from exc
    return RagIndexResponse(**result)


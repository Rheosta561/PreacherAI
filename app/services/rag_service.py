"""Persistent Chroma index for fitness knowledge documents.

Supports both local persistence (``CHROMA_PERSIST_DIRECTORY``) and Chroma
Cloud (hosted) when ``CHROMA_USE_CLOUD`` is enabled with a cloud API key,
tenant, and database.

The vector store can be initialised from one or many PDF documents. Each
document's text is extracted, chunked, embedded with NVIDIA Nemotron, and
added to the same Chroma collection so the chat API can retrieve across all
ingested sources.
"""

from __future__ import annotations

import hashlib
import ipaddress
import logging
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.core.config import settings
from app.rag.nemotron_embeddings import NemotronEmbeddings

logger = logging.getLogger(__name__)
COLLECTION_NAME = "fitness_knowledge_nemotron35"
_vector_store: Chroma | None = None
_index_ready: bool = False


def _resolve_path(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[2] / path
    return path


def _get_chroma_client():
    """Return a Chroma Cloud client when cloud mode is enabled, else None."""
    if not settings.CHROMA_USE_CLOUD or not settings.CHROMA_CLOUD_API_KEY:
        return None
    from chromadb import CloudClient

    return CloudClient(
        api_key=settings.CHROMA_CLOUD_API_KEY,
        tenant=settings.CHROMA_CLOUD_TENANT,
        database=settings.CHROMA_CLOUD_DATABASE,
    )


def _load_chunks(pdf_path: Path) -> tuple[list[Document], str]:
    """Extract text chunks from a single PDF and return them with a file digest."""
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    digest = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    reader = PdfReader(str(pdf_path))
    pages = [
        Document(
            page_content=(page.extract_text() or "").strip(),
            metadata={"source": str(pdf_path), "file_name": pdf_path.name, "page_number": number},
        )
        for number, page in enumerate(reader.pages, start=1)
    ]
    pages = [page for page in pages if page.page_content]
    if not pages:
        raise ValueError(f"The PDF contains no extractable text: {pdf_path}")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.RAG_CHUNK_SIZE,
        chunk_overlap=settings.RAG_CHUNK_OVERLAP,
        add_start_index=True,
    )
    chunks = splitter.split_documents(pages)
    if not chunks:
        raise ValueError(f"The PDF yielded no chunks: {pdf_path}")
    return chunks, digest


def _chunks_from_text(text: str, *, source: str, title: str) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.RAG_CHUNK_SIZE,
        chunk_overlap=settings.RAG_CHUNK_OVERLAP,
        add_start_index=True,
    )
    chunks = splitter.create_documents(
        [text], metadatas=[{"source": source, "file_name": title}]
    )
    if not chunks:
        raise ValueError(f"No extractable text found for source: {source}")
    return chunks


def _load_pdf_bytes(content: bytes, filename: str, source: str) -> tuple[list[Document], str]:
    import io

    digest = hashlib.sha256(content).hexdigest()
    reader = PdfReader(io.BytesIO(content))
    pages = [
        Document(
            page_content=(page.extract_text() or "").strip(),
            metadata={"source": source, "file_name": filename, "page_number": number},
        )
        for number, page in enumerate(reader.pages, start=1)
    ]
    pages = [page for page in pages if page.page_content]
    if not pages:
        raise ValueError("The PDF contains no extractable text")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.RAG_CHUNK_SIZE,
        chunk_overlap=settings.RAG_CHUNK_OVERLAP,
        add_start_index=True,
    )
    chunks = splitter.split_documents(pages)
    if not chunks:
        raise ValueError("The PDF yielded no chunks")
    return chunks, digest


def _load_web_article(url: str) -> tuple[list[Document], str]:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("Provide a valid public HTTP(S) article URL")
    try:
        addresses = {ipaddress.ip_address(parsed.hostname)}
    except ValueError:
        import socket

        addresses = {
            ipaddress.ip_address(result[4][0])
            for result in socket.getaddrinfo(parsed.hostname, None)
        }
    if any(not address.is_global for address in addresses):
        raise ValueError("URL must resolve to a public host")
    current_url = url
    for _ in range(6):
        with httpx.Client(follow_redirects=False, timeout=30) as client:
            response = client.get(
                current_url, headers={"User-Agent": "PreacherClanRAG/1.0"}
            )
        if not response.is_redirect:
            break
        location = response.headers.get("location")
        if not location:
            raise ValueError("Web page redirect has no target")
        from urllib.parse import urljoin

        current_url = urljoin(current_url, location)
        redirected = urlparse(current_url)
        if redirected.scheme not in ("http", "https") or not redirected.hostname:
            raise ValueError("Redirect target must be a public HTTP(S) URL")
        if redirected.hostname != parsed.hostname:
            raise ValueError("Cross-host article redirects are not supported")
    else:
        raise ValueError("Web page exceeded the redirect limit")
    # Resolve again after redirects so a DNS change cannot redirect to a
    # private or link-local address.
    try:
        final_ips = {ipaddress.ip_address(urlparse(current_url).hostname)}
    except ValueError:
        import socket

        final_ips = {
            ipaddress.ip_address(result[4][0])
            for result in socket.getaddrinfo(urlparse(current_url).hostname, None)
        }
    if any(not address.is_global for address in final_ips):
        raise ValueError("Redirect target must resolve to a public host")
    response.raise_for_status()
    content_type = response.headers.get("content-type", "").lower()
    if "text/html" not in content_type:
        raise ValueError("The URL did not return an HTML article")
    soup = BeautifulSoup(response.text, "html.parser")
    for element in soup(["script", "style", "noscript", "nav", "footer", "header"]):
        element.decompose()
    root = soup.find("article") or soup.find("main") or soup.body or soup
    text = "\n".join(line.strip() for line in root.get_text("\n").splitlines() if line.strip())
    title = soup.title.get_text(" ", strip=True) if soup.title else parsed.hostname
    if not text.strip():
        raise ValueError("The web page contains no extractable article text")
    digest = hashlib.sha256(text.encode()).hexdigest()
    return _chunks_from_text(text, source=url, title=title), digest


def _load_chunks_from_sources(pdf_paths: list[Path]) -> tuple[list[Document], str]:
    """Load and chunk every PDF in ``pdf_paths``; return merged chunks + combined digest."""
    all_chunks: list[Document] = []
    digests: list[str] = []
    for pdf_path in pdf_paths:
        chunks, digest = _load_chunks(pdf_path)
        all_chunks.extend(chunks)
        digests.append(digest)
    if not all_chunks:
        raise ValueError("No extractable text found in any provided PDF.")
    combined_digest = hashlib.sha256("".join(sorted(digests)).encode()).hexdigest()
    return all_chunks, combined_digest


def _default_pdf_paths() -> list[Path]:
    """Resolve the default PDF path(s) from settings."""
    default = _resolve_path(settings.RAG_PDF_PATH)
    if default.is_file():
        return [default]
    # Allow RAG_PDF_PATH to point at a directory of PDFs.
    if default.is_dir():
        return sorted(p for p in default.iterdir() if p.suffix.lower() == ".pdf")
    return [default]


def _open_vector_store() -> Chroma:
    client = _get_chroma_client()
    return Chroma(
        collection_name=COLLECTION_NAME,
        client=client,
        persist_directory=None if client else str(_resolve_path(settings.CHROMA_PERSIST_DIRECTORY)),
        embedding_function=NemotronEmbeddings(),
    )


def _add_source(chunks: list[Document], *, source_id: str, digest: str) -> dict:
    global _vector_store, _index_ready
    store = _vector_store or _open_vector_store()
    existing = store._collection.get(where={"source_id": source_id}, include=["metadatas"])
    existing_ids = existing.get("ids", [])
    existing_metadata = existing.get("metadatas", [])
    if existing_ids and existing_metadata and all(
        metadata.get("source_sha256") == digest for metadata in existing_metadata
    ):
        _vector_store = store
        _index_ready = True
        return {"success": True, "source": chunks[0].metadata.get("source"), "chunks_indexed": 0, "already_indexed": True}
    if existing_ids:
        store.delete(ids=existing_ids)

    for chunk in chunks:
        chunk.metadata["source_id"] = source_id
        chunk.metadata["source_sha256"] = digest
    store.add_documents(chunks)
    _vector_store = store
    _index_ready = True
    return {"success": True, "source": chunks[0].metadata.get("source"), "chunks_indexed": len(chunks), "already_indexed": False}


def index_pdf_upload(content: bytes, filename: str) -> dict:
    safe_name = Path(filename).name or "document.pdf"
    if Path(safe_name).suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported")
    source_id = "pdf:" + hashlib.sha256(content).hexdigest()
    chunks, digest = _load_pdf_bytes(content, safe_name, source_id)
    return _add_source(chunks, source_id=source_id, digest=digest)


def index_web_article(url: str) -> dict:
    chunks, digest = _load_web_article(url)
    return _add_source(chunks, source_id="url:" + url, digest=digest)


def initialize_vector_store(pdf_paths: Optional[list[Path]] = None) -> Chroma:
    """Open (or create) the Chroma collection and embed the given PDFs.

    Args:
        pdf_paths: Explicit list of PDF files to index. When omitted, falls
            back to ``settings.RAG_PDF_PATH`` (a single file or a directory).

    When Chroma Cloud is configured, connects to the hosted collection
    instead of a local persist directory. The collection is (re)created when
    its metadata (source set, embedding model, chunking params) changes.
    """
    global _vector_store

    sources = pdf_paths or _default_pdf_paths()
    chunks, sources_digest = _load_chunks_from_sources(sources)

    collection_metadata = {
        "sources_sha256": sources_digest,
        "source_count": str(len(sources)),
        "embedding_model": settings.NVIDIA_EMBEDDING_MODEL,
        "embedding_dimensions": str(settings.NVIDIA_EMBEDDING_DIMENSIONS),
        "chunk_size": str(settings.RAG_CHUNK_SIZE),
        "chunk_overlap": str(settings.RAG_CHUNK_OVERLAP),
    }

    embedder = NemotronEmbeddings()
    client = _get_chroma_client()

    store = Chroma(
        collection_name=COLLECTION_NAME,
        client=client,
        persist_directory=None if client else str(_resolve_path(settings.CHROMA_PERSIST_DIRECTORY)),
        embedding_function=embedder,
    )

    current_metadata = store._collection.metadata or {}
    current_count = store._collection.count()

    if current_count and current_metadata == collection_metadata:
        logger.info("Reusing %d chunks from Chroma collection '%s'", current_count, COLLECTION_NAME)
        _vector_store = store
        _index_ready = True
        return store

    if current_count or current_metadata:
        store.delete_collection()
        store = Chroma(
            collection_name=COLLECTION_NAME,
            client=client,
            persist_directory=None if client else str(_resolve_path(settings.CHROMA_PERSIST_DIRECTORY)),
            embedding_function=embedder,
            collection_metadata=collection_metadata,
        )
    elif not current_metadata:
        store._collection.modify(metadata=collection_metadata)

    logger.info(
        "Embedding %d chunks from %d source(s) through NVIDIA Nemotron",
        len(chunks),
        len(sources),
    )
    for start in range(0, len(chunks), settings.RAG_INDEX_CHUNK_BATCH_SIZE):
        store.add_documents(chunks[start : start + settings.RAG_INDEX_CHUNK_BATCH_SIZE])
    _vector_store = store
    _index_ready = True
    logger.info("Indexed %d chunks into Chroma collection '%s'", len(chunks), COLLECTION_NAME)
    return store


def is_index_ready() -> bool:
    """Return True once a non-empty persisted or in-memory index is available."""
    global _vector_store, _index_ready
    if _vector_store is None:
        try:
            store = _open_vector_store()
            if store._collection.count() > 0:
                _vector_store = store
                _index_ready = True
        except Exception:
            return False
    return _index_ready and _vector_store is not None


def retrieve_training_passages(query: str, limit: int | None = None) -> list[Document]:
    """Retrieve the most relevant chunks across all indexed documents."""
    if _vector_store is None:
        is_index_ready()
    if _vector_store is None:
        raise RuntimeError("The vector index is not ready")
    return _vector_store.similarity_search(query, k=limit or settings.RAG_TOP_K)

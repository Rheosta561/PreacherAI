"""Pinecone hosted vector index for fitness knowledge documents."""

from __future__ import annotations

import hashlib
import ipaddress
import logging
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import DenseVectorQuery, EmbedQuery, Pinecone
from pypdf import PdfReader

from app.core.config import settings
from app.rag.nemotron_embeddings import NemotronEmbeddings

logger = logging.getLogger(__name__)
_vector_store: "PineconeRagStore | None" = None
_index_ready: bool = False


def _is_pinecone_not_found(exc: Exception) -> bool:
    return type(exc).__name__ in {"NotFoundException", "NotFoundError"}


def _is_namespace_not_found(exc: Exception) -> bool:
    return "namespace not found" in str(exc).lower()


class PineconeRagStore:
    """Pinecone Documents API adapter for schema-based indexes.

    Uses Pinecone-hosted embeddings when the schema declares an integrated
    embedding text field. When it declares a dense-vector field instead, it
    uses the hosted NVIDIA Nemotron embeddings and writes those vectors.
    """

    def __init__(self) -> None:
        self.client = Pinecone(api_key=settings.PINECONE_API_KEY)
        description = self.client.indexes.describe(settings.PINECONE_INDEX_NAME)
        self.index = self.client.index(name=settings.PINECONE_INDEX_NAME)
        schema = description.schema.to_dict() if description.schema else {}
        fields = schema.get("fields", {})
        embedded_fields = [
            name
            for name, field in fields.items()
            if field.get("type") == "string" and field.get("embed")
        ]
        vector_fields = [
            name for name, field in fields.items() if field.get("type") == "dense_vector"
        ]
        self.title_field = next(
            (name for name, field in fields.items() if name == "title" and field.get("type") == "string"),
            None,
        )
        if embedded_fields:
            self.mode = "pinecone_integrated"
            self.embedding_field = embedded_fields[0]
            self.vector_field = None
            embed_spec = fields[self.embedding_field]["embed"]
            self.embedding_model = embed_spec.get("model", "Pinecone integrated embedding")
        elif vector_fields:
            self.mode = "nvidia_nemotron"
            self.embedding_field = None
            self.vector_field = vector_fields[0]
            self.embedding_model = settings.NVIDIA_EMBEDDING_MODEL
            vector_spec = fields[self.vector_field]
            if vector_spec.get("dimension") != settings.NVIDIA_EMBEDDING_DIMENSIONS:
                raise RuntimeError(
                    f"Pinecone vector field '{self.vector_field}' has dimension "
                    f"{vector_spec.get('dimension')}; NVIDIA embedding configuration "
                    f"requires {settings.NVIDIA_EMBEDDING_DIMENSIONS}."
                )
        else:
            raise RuntimeError(
                f"Pinecone index '{settings.PINECONE_INDEX_NAME}' has no integrated "
                "embedding text field or dense_vector field in its schema."
            )
        logger.info(
            "Pinecone Documents API ready index=%s mode=%s embedding=%s field=%s",
            settings.PINECONE_INDEX_NAME,
            self.mode,
            self.embedding_model,
            self.embedding_field or self.vector_field,
        )

    def fetch(self, ids: list[str]) -> dict:
        found = {}
        for start in range(0, len(ids), 50):
            response = self.index.documents.fetch(
                ids=ids[start : start + 50], namespace=settings.PINECONE_NAMESPACE
            )
            found.update(response.documents)
        return found

    def delete_source(self, source_id: str) -> None:
        self.index.documents.delete(
            namespace=settings.PINECONE_NAMESPACE,
            filter={"source_id": {"$eq": source_id}},
        )

    def upsert(self, chunks: list[Document], ids: list[str]) -> None:
        embeddings = None
        if self.mode == "nvidia_nemotron":
            embeddings = NemotronEmbeddings().embed_documents(
                [chunk.page_content for chunk in chunks]
            )
        records = []
        for offset, chunk in enumerate(chunks):
            record = {"_id": ids[offset]}
            if self.mode == "pinecone_integrated":
                record[self.embedding_field] = chunk.page_content
            else:
                record["page_content"] = chunk.page_content
                record[self.vector_field] = embeddings[offset]
            if self.title_field:
                record[self.title_field] = chunk.metadata.get("file_name", "")
            record.update(chunk.metadata)
            records.append(record)
        self.index.documents.upsert(
            namespace=settings.PINECONE_NAMESPACE,
            documents=records,
        )

    def similarity_search(self, query: str, k: int) -> list[Document]:
        if self.mode == "pinecone_integrated":
            score_by = [EmbedQuery(field=self.embedding_field, query=query)]
        else:
            vector = NemotronEmbeddings().embed_query(query)
            score_by = [DenseVectorQuery(field=self.vector_field, values=vector)]
        response = self.index.documents.search(
            namespace=settings.PINECONE_NAMESPACE,
            top_k=k,
            score_by=score_by,
            include_fields=["*"],
        )
        results = []
        for match in response.matches:
            record = match.to_dict()
            content_field = self.embedding_field if self.mode == "pinecone_integrated" else "page_content"
            page_content = record.pop(content_field, "")
            record.pop("_id", None)
            record.pop("_score", None)
            if self.vector_field:
                record.pop(self.vector_field, None)
            results.append(Document(page_content=page_content, metadata=record))
        return results


def _resolve_path(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[2] / path
    return path


def _open_vector_store() -> PineconeRagStore:
    """Connect to the configured Pinecone index and namespace."""
    if not settings.PINECONE_API_KEY:
        raise RuntimeError("PINECONE_API_KEY is required for hosted RAG")
    logger.info(
        "Connecting to Pinecone index=%s namespace=%s",
        settings.PINECONE_INDEX_NAME,
        settings.PINECONE_NAMESPACE,
    )
    try:
        store = PineconeRagStore()
    except Exception as exc:
        if _is_pinecone_not_found(exc):
            message = (
                f"Pinecone index '{settings.PINECONE_INDEX_NAME}' was not found. "
                "Create that index in Pinecone or set PINECONE_INDEX_NAME to an "
                "existing dense index with the configured embedding dimension."
            )
            logger.error("%s", message)
            raise RuntimeError(message) from exc
        logger.exception(
            "Could not initialize Pinecone index=%s namespace=%s",
            settings.PINECONE_INDEX_NAME,
            settings.PINECONE_NAMESPACE,
        )
        raise
    logger.info("Connected to Pinecone index=%s", settings.PINECONE_INDEX_NAME)
    return store


def _chunk_ids(source_id: str, digest: str, count: int) -> list[str]:
    return [
        hashlib.sha256(f"{source_id}:{digest}:{i}".encode()).hexdigest()
        for i in range(count)
    ]


def _source_matches(
    store: PineconeRagStore, source_id: str, digest: str, chunks: list[Document]
) -> bool | None:
    """Check the deterministic chunk IDs without making an embedding request."""
    ids = _chunk_ids(source_id, digest, len(chunks))
    try:
        found = store.fetch(ids)
    except Exception as exc:
        if _is_namespace_not_found(exc):
            logger.info(
                "Pinecone namespace=%s is empty; first document will create it",
                settings.PINECONE_NAMESPACE,
            )
            return None
        raise
    return len(found) == len(ids) and all(
        (document.get("source_sha256") if hasattr(document, "get") else None) == digest
        for document in found.values()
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


def _default_pdf_paths() -> list[Path]:
    """Resolve the default PDF path(s) from settings."""
    default = _resolve_path(settings.RAG_PDF_PATH)
    if default.is_file():
        return [default]
    # Allow RAG_PDF_PATH to point at a directory of PDFs.
    if default.is_dir():
        return sorted(p for p in default.iterdir() if p.suffix.lower() == ".pdf")
    return [default]


def _add_source(chunks: list[Document], *, source_id: str, digest: str) -> dict:
    global _vector_store, _index_ready
    store = _vector_store or _open_vector_store()
    source_exists = _source_matches(store, source_id, digest, chunks)
    if source_exists is True:
        logger.info("RAG source already indexed source_id=%s chunks=%d", source_id, len(chunks))
        _vector_store = store
        _index_ready = True
        return {"success": True, "source": chunks[0].metadata.get("source"), "chunks_indexed": 0, "already_indexed": True}
    if source_exists is False:
        try:
            store.delete_source(source_id)
        except Exception as exc:
            if not _is_namespace_not_found(exc):
                raise
            logger.info(
                "Pinecone namespace=%s has no existing vectors to replace",
                settings.PINECONE_NAMESPACE,
            )

    for chunk in chunks:
        chunk.metadata["source_id"] = source_id
        chunk.metadata["source_sha256"] = digest
    ids = _chunk_ids(source_id, digest, len(chunks))
    for start in range(0, len(chunks), settings.RAG_INDEX_CHUNK_BATCH_SIZE):
        batch_end = min(start + settings.RAG_INDEX_CHUNK_BATCH_SIZE, len(chunks))
        logger.info(
            "Upserting Pinecone documents source_id=%s chunks=%d-%d of %d",
            source_id,
            start + 1,
            batch_end,
            len(chunks),
        )
        store.upsert(
            chunks[start : start + settings.RAG_INDEX_CHUNK_BATCH_SIZE],
            ids[start : start + settings.RAG_INDEX_CHUNK_BATCH_SIZE],
        )
    _vector_store = store
    _index_ready = True
    return {"success": True, "source": chunks[0].metadata.get("source"), "chunks_indexed": len(chunks), "already_indexed": False}


def index_pdf_upload(content: bytes, filename: str) -> dict:
    safe_name = Path(filename).name or "document.pdf"
    if Path(safe_name).suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported")
    source_id = "pdf:" + hashlib.sha256(content).hexdigest()
    logger.info("Extracting uploaded PDF filename=%s bytes=%d", safe_name, len(content))
    chunks, digest = _load_pdf_bytes(content, safe_name, source_id)
    logger.info("Extracted PDF filename=%s chunks=%d", safe_name, len(chunks))
    return _add_source(chunks, source_id=source_id, digest=digest)


def index_web_article(url: str) -> dict:
    logger.info("Fetching fitness article for RAG url=%s", url)
    chunks, digest = _load_web_article(url)
    logger.info("Extracted article url=%s chunks=%d", url, len(chunks))
    return _add_source(chunks, source_id="url:" + url, digest=digest)


def index_configured_pdfs() -> dict:
    """Index the PDF file or directory configured by ``RAG_PDF_PATH``."""
    paths = _default_pdf_paths()
    if not paths:
        raise FileNotFoundError(f"No PDF files found at configured path: {settings.RAG_PDF_PATH}")
    results = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Configured PDF not found: {path}")
        results.append(index_pdf_upload(path.read_bytes(), path.name))
    return {
        "success": True,
        "files_indexed": len(results),
        "chunks_indexed": sum(item["chunks_indexed"] for item in results),
        "already_indexed": all(item["already_indexed"] for item in results),
        "results": results,
    }


def initialize_vector_store(pdf_paths: Optional[list[Path]] = None) -> PineconeRagStore:
    """Connect to Pinecone and index configured PDFs when provided.

    Args:
        pdf_paths: Explicit list of PDF files to index. When omitted, falls
            back to ``settings.RAG_PDF_PATH`` (a single file or a directory).

    Pinecone's index is managed separately and must match the embedding dimension.
    """
    global _vector_store

    sources = pdf_paths or _default_pdf_paths()
    store = _open_vector_store()
    for source_path in sources:
        chunks, digest = _load_chunks(source_path)
        source_id = "pdf:" + str(source_path.resolve())
        result = _add_source(chunks, source_id=source_id, digest=digest)
        logger.info("Pinecone indexed source %s: %s", source_path.name, result)
    _vector_store = store
    _index_ready = True
    logger.info("Pinecone index '%s' is ready", settings.PINECONE_INDEX_NAME)
    return store


def is_index_ready() -> bool:
    """Return True once a non-empty persisted or in-memory index is available."""
    global _vector_store, _index_ready
    if not settings.PINECONE_API_KEY:
        return False
    if _vector_store is None:
        try:
            store = _open_vector_store()
            stats = store.index.describe_index_stats()
            namespaces = stats.get("namespaces", {}) if isinstance(stats, dict) else stats.namespaces
            namespace_stats = namespaces.get(settings.PINECONE_NAMESPACE, {})
            count = (
                namespace_stats.get("vector_count", 0)
                if isinstance(namespace_stats, dict)
                else namespace_stats.vector_count
            )
            if count > 0:
                _vector_store = store
                _index_ready = True
        except Exception:
            logger.exception("Could not check Pinecone RAG readiness")
            return False
    return _index_ready and _vector_store is not None


def retrieve_training_passages(query: str, limit: int | None = None) -> list[Document]:
    """Retrieve the most relevant chunks across all indexed documents."""
    if _vector_store is None:
        is_index_ready()
    if _vector_store is None:
        raise RuntimeError("The vector index is not ready")
    return _vector_store.similarity_search(query, k=limit or settings.RAG_TOP_K)


def get_index_status() -> dict:
    """Return safe diagnostics for the configured Pinecone namespace."""
    status = {
        "backend": "pinecone",
        "index_name": settings.PINECONE_INDEX_NAME,
        "namespace": settings.PINECONE_NAMESPACE,
        "configured": bool(settings.PINECONE_API_KEY),
        "embedding_provider": None,
        "embedding_model": None,
        "ready": False,
        "vector_count": 0,
    }
    if not status["configured"]:
        return status
    try:
        store = _vector_store or _open_vector_store()
        status["embedding_provider"] = store.mode
        status["embedding_model"] = store.embedding_model
        stats = store.index.describe_index_stats()
        namespaces = stats.get("namespaces", {}) if isinstance(stats, dict) else stats.namespaces
        namespace_stats = namespaces.get(settings.PINECONE_NAMESPACE, {})
        count = (
            namespace_stats.get("vector_count", 0)
            if isinstance(namespace_stats, dict)
            else namespace_stats.vector_count
        )
        status["vector_count"] = count
        status["ready"] = count > 0
        return status
    except Exception as exc:
        if _is_pinecone_not_found(exc) or "Pinecone index" in str(exc):
            status["error"] = str(exc)
            logger.warning("Pinecone RAG is not configured: %s", exc)
        else:
            logger.exception(
                "Pinecone RAG status check failed index=%s namespace=%s",
                settings.PINECONE_INDEX_NAME,
                settings.PINECONE_NAMESPACE,
            )
            status["error"] = "Unable to query the configured Pinecone index; see service logs."
        return status

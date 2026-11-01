"""Document loading stage of the ingestion pipeline.

Loads fitness information from supported sources (PDF documents and web
articles), extracts readable text and metadata, and returns a uniform
``LoadedDocument`` representation. Loading failures are captured as
``LoadResult.error`` rather than raised, so the pipeline can report and
continue gracefully.

Supported sources:
    * local PDF file paths
    * publicly accessible article URLs

No authentication, paywall, or access-restriction bypass is attempted.
"""

from __future__ import annotations

import logging
import mimetypes
import os
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Optional

import requests

try:
    from bs4 import BeautifulSoup  # type: ignore

    _HAS_BS4 = True
except ImportError:  # pragma: no cover - optional dependency
    BeautifulSoup = None  # type: ignore[assignment]
    _HAS_BS4 = False

logger = logging.getLogger(__name__)

# Default user agent used when fetching web articles. Identifies the client
# honestly and does not attempt to impersonate a browser or bypass restrictions.
DEFAULT_USER_AGENT = "PreacherClanFitnessIngestion/1.0"


class DocumentLoaderError(Exception):
    """Base exception for document loading failures."""


class UnsupportedSourceError(DocumentLoaderError):
    """Raised when a source is not a supported PDF path or HTTP(S) URL."""


@dataclass
class LoadedDocument:
    """Result of a successful document load.

    Attributes:
        text: Extracted readable text (may be empty for text-free PDFs).
        source_type: Either ``"pdf"`` or ``"web"``.
        source: The original source identifier (file path or URL).
        title: Document title when available, else the file name / URL.
        page_count: Number of pages for PDFs, ``None`` for web articles.
        source_url: Original URL for web articles, ``None`` for PDFs.
        file_path: Local file path for PDFs, ``None`` for web articles.
        metadata: Additional source-specific metadata.
    """

    text: str
    source_type: str
    source: str
    title: str
    page_count: Optional[int] = None
    source_url: Optional[str] = None
    file_path: Optional[str] = None
    metadata: dict = field(default_factory=dict)


@dataclass
class LoadResult:
    """Union result of a document load attempt.

    Exactly one of ``document`` or ``error`` is populated.
    """

    document: Optional[LoadedDocument] = None
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.document is not None and self.error is None


class DocumentLoader:
    """Loads documents from supported sources into ``LoadedDocument`` instances."""

    def __init__(self, user_agent: str = DEFAULT_USER_AGENT, request_timeout: int = 30) -> None:
        self.user_agent = user_agent
        self.request_timeout = request_timeout

    # ------------------------------------------------------------------ public

    def load(self, source: str) -> LoadResult:
        """Load ``source`` (PDF path or article URL) into a ``LoadResult``.

        Failures (unreadable PDF, HTTP error, empty content, unsupported
        source) are returned as ``LoadResult.error`` rather than raised.
        """
        if not source or not isinstance(source, str) or not source.strip():
            return LoadResult(error="source must be a non-empty string.")

        source = source.strip()

        try:
            if self._is_url(source):
                return self._load_web(source)
            if self._is_pdf_path(source):
                return self._load_pdf(source)
            return LoadResult(
                error=(
                    "Unsupported source. Provide a local PDF file path or a "
                    "publicly accessible HTTP(S) article URL."
                )
            )
        except DocumentLoaderError as exc:
            # Expected, handled failures.
            return LoadResult(error=str(exc))
        except Exception:  # pragma: no cover - defensive boundary
            logger.exception("Unexpected error loading source %r", source)
            return LoadResult(error=f"Failed to load source: {exc!s}")

    # ------------------------------------------------------------------ routing

    @staticmethod
    def _is_url(source: str) -> bool:
        return source.lower().startswith(("http://", "https://"))

    @staticmethod
    def _is_pdf_path(source: str) -> bool:
        if not os.path.exists(source):
            return False
        mime, _ = mimetypes.guess_type(source)
        return mime == "application/pdf" or source.lower().endswith(".pdf")

    # ------------------------------------------------------------------ PDF loading

    def _load_pdf(self, file_path: str) -> LoadResult:
        """Load text from a local PDF file.

        Requires ``pypdf``. When ``pypdf`` is not installed, returns a
        ``LoadResult.error`` explaining the missing dependency so the pipeline
        can report it gracefully instead of crashing.
        """
        try:
            import pypdf  # type: ignore
        except ImportError:
            return LoadResult(
                error=(
                    "PDF loading requires the 'pypdf' package, which is not "
                    "installed. Install it (e.g. `uv add pypdf`) to ingest PDF "
                    f"documents. Source: {file_path}"
                )
            )

        if not os.path.isfile(file_path):
            return LoadResult(error=f"PDF file not found: {file_path}")

        try:
            reader = pypdf.PdfReader(file_path)
        except Exception as exc:  # unreadable / corrupted PDF
            return LoadResult(error=f"Unable to read PDF '{file_path}': {exc}")

        page_count = len(reader.pages)
        title = self._extract_pdf_title(reader, file_path)

        texts: list[str] = []
        for index, page in enumerate(reader.pages):
            try:
                page_text = page.extract_text() or ""
            except Exception:  # individual page failure - skip page, continue
                logger.warning("Failed to extract text from page %d of %s", index + 1, file_path)
                continue
            if page_text.strip():
                # Preserve page provenance in a lightweight, parseable form.
                texts.append(f"\n[[PAGE {index + 1}]]\n{page_text}")

        text = "\n".join(texts).strip()

        if not text:
            # Text-free (e.g. scanned without OCR) or empty PDF: not an error,
            # but reported as empty so downstream stages can decide.
            logger.info("PDF '%s' contains no extractable text (page_count=%d).", file_path, page_count)
            return LoadResult(
                document=LoadedDocument(
                    text="",
                    source_type="pdf",
                    source=file_path,
                    title=title,
                    page_count=page_count,
                    file_path=file_path,
                    metadata={"text_free": True, "page_count": page_count},
                )
            )

        return LoadResult(
            document=LoadedDocument(
                text=text,
                source_type="pdf",
                source=file_path,
                title=title,
                page_count=page_count,
                file_path=file_path,
                metadata={"page_count": page_count, "text_free": False},
            )
        )

    @staticmethod
    def _extract_pdf_title(reader, file_path: str) -> str:
        try:
            metadata = reader.metadata
            if metadata and metadata.title:
                return str(metadata.title).strip()
        except Exception:  # pragma: no cover - defensive
            logger.debug("Could not read PDF metadata for %s", file_path)
        return os.path.basename(file_path)

    # ------------------------------------------------------------------ Web article loading

    def _load_web(self, url: str) -> LoadResult:
        """Fetch a publicly accessible article and extract readable text.

        Uses ``requests`` for the HTTP fetch and the standard-library
        ``html.parser`` for readability extraction. No authentication,
        cookies, or paywall bypass is attempted. HTTP failures and empty
        content are reported as load errors.
        """
        headers = {"User-Agent": self.user_agent, "Accept": "text/html,*/*"}
        try:
            response = requests.get(url, headers=headers, timeout=self.request_timeout)
        except requests.RequestException as exc:
            return LoadResult(error=f"Failed to fetch article '{url}': {exc}")

        if response.status_code >= 400:
            return LoadResult(
                error=(
                    f"Article '{url}' returned HTTP {response.status_code}; "
                    "inaccessible or restricted."
                )
            )

        content_type = (response.headers.get("Content-Type") or "").lower()
        if "text/html" not in content_type and "html" not in content_type:
            return LoadResult(
                error=(
                    f"Source '{url}' is not HTML (Content-Type: {content_type or 'unknown'}); "
                    "only HTML articles are supported."
                )
            )

        html = response.text
        if not html.strip():
            return LoadResult(error=f"Article '{url}' returned empty content.")

        if _HAS_BS4:
            title, text = _extract_with_bs4(html, url)
        else:
            extractor = _ArticleExtractor()
            extractor.feed(html)
            title = extractor.title or self._title_from_url(url)
            text = extractor.text.strip()

        if not text:
            return LoadResult(
                error=f"Article '{url}' contained no readable text after extraction."
            )

        return LoadResult(
            document=LoadedDocument(
                text=text,
                source_type="web",
                source=url,
                title=title,
                source_url=url,
                metadata={
                    "status_code": response.status_code,
                    "content_type": content_type or None,
                },
            )
        )

    @staticmethod
    def _title_from_url(url: str) -> str:
        from urllib.parse import unquote, urlparse

        path = urlparse(url).path
        segment = path.rstrip("/").split("/")[-1]
        segment = unquote(segment).replace("-", " ").replace("_", " ")
        return segment or url


class _ArticleExtractor(HTMLParser):
    """Extracts readable article text and title from HTML using html.parser.

    Heuristic readability: keeps common content-bearing tags (p, h1-h6, li,
    blockquote, pre, code) and discards scripts, styles, nav, header/footer
    and other boilerplate where structurally distinguishable.
    """

    CONTENT_TAGS = {"p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "blockquote", "pre", "code"}
    CONTAINER_TAGS = {"article", "main", "section", "body"}
    SKIP_TAGS = {"script", "style", "noscript", "header", "footer", "nav", "aside", "form"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self._parts: list[str] = []
        self._title_found = False
        self._capture_title = False
        self._skip_depth = 0
        self._in_content = 0
        self._current_tag: Optional[str] = None

    # HTMLParser callbacks ----------------------------------------------------

    def handle_starttag(self, tag: str, attrs: list) -> None:
        tag = tag.lower()
        if tag == "title" and not self._title_found:
            self._capture_title = True
        if tag in self.SKIP_TAGS:
            self._skip_depth += 1
        if tag in self.CONTENT_TAGS and self._skip_depth == 0:
            self._parts.append("\n")
        if tag in {"h1", "h2", "h3", "h4", "h5", "h6"} and self._skip_depth == 0:
            self._parts.append("\n")
        if tag in self.CONTAINER_TAGS and self._skip_depth == 0:
            self._in_content += 1
        self._current_tag = tag

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag == "title":
            self._capture_title = False
        if tag in self.SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        if tag in self.CONTENT_TAGS and self._skip_depth == 0:
            self._parts.append("\n")
        if tag in self.CONTAINER_TAGS and self._in_content > 0:
            self._in_content -= 1
        self._current_tag = None

    def handle_startendtag(self, tag: str, attrs: list) -> None:
        tag = tag.lower()
        if tag == "br" and self._skip_depth == 0:
            self._parts.append("\n")
        if tag == "img":
            alt = dict(attrs).get("alt")
            if alt and self._skip_depth == 0:
                self._parts.append(f" [{alt}] ")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._capture_title and not self._title_found:
            cleaned = data.strip()
            if cleaned:
                self.title = cleaned
                self._title_found = True
            return
        if self._in_content == 0 and self._current_tag not in self.CONTENT_TAGS:
            return
        text = data.strip()
        if text:
            self._parts.append(text)

    @property
    def text(self) -> str:
        raw = " ".join(part.strip() for part in self._parts if part.strip())
        raw = re.sub(r"\s+", " ", raw)
        raw = re.sub(r"\n{3,}", "\n\n", raw)
        return raw.strip()


def _extract_with_bs4(html: str, url: str) -> tuple[str, str]:
    """Extract title and readable text using BeautifulSoup (preferred).

    Removes scripts, styles, nav/header/footer/aside boilerplate and keeps
    content-bearing tags. Falls back gracefully if bs4 is missing.
    """
    from urllib.parse import unquote, urlparse

    soup = BeautifulSoup(html, "html.parser")

    # Remove non-content elements.
    for tag in soup(
        ["script", "style", "noscript", "nav", "header", "footer", "aside", "form"]
    ):
        tag.decompose()

    title = ""
    title_tag = soup.find("title")
    if title_tag and title_tag.get_text(strip=True):
        title = title_tag.get_text(strip=True)
    if not title:
        path = urlparse(url).path
        segment = path.rstrip("/").split("/")[-1]
        title = unquote(segment).replace("-", " ").replace("_", " ") or url

    # Prefer <article>/<main>, fall back to body.
    root = soup.find("article") or soup.find("main") or soup.body or soup
    parts: list[str] = []
    for element in root.find_all(
        ["p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "blockquote", "pre", "code"]
    ):
        text = element.get_text(" ", strip=True)
        if text:
            parts.append(text)

    raw = "\n".join(parts)
    raw = re.sub(r"\n{3,}", "\n\n", raw)
    raw = re.sub(r"\s+", " ", raw)
    return title, raw.strip()


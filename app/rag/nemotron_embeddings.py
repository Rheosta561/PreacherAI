"""NVIDIA hosted Nemotron 3.5 Embed 1B, with passage/query modes."""
from __future__ import annotations

import time
from typing import Literal

import httpx
from langchain_core.embeddings import Embeddings

from app.core.config import settings


class NemotronEmbeddings(Embeddings):
    def __init__(self) -> None:
        if not settings.NVIDIA_API_KEY:
            raise RuntimeError("NVIDIA_API_KEY is required for Nemotron embedding inference")
        self.model = settings.NVIDIA_EMBEDDING_MODEL
        self.endpoint = settings.NVIDIA_EMBEDDING_BASE_URL.rstrip("/") + "/embeddings"

    def _embed(self, texts: list[str], mode: Literal["passage", "query"]) -> list[list[float]]:
        if not texts:
            return []
        headers = {
            "Authorization": f"Bearer {settings.NVIDIA_API_KEY}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
        body = {
            "model": self.model,
            "input": texts,
            "input_type": mode,
            "encoding_format": "float",
            "dimensions": settings.NVIDIA_EMBEDDING_DIMENSIONS,
            "truncate": "END",
        }
        last_error: Exception | None = None
        for attempt in range(4):
            try:
                response = httpx.post(self.endpoint, headers=headers, json=body, timeout=90.0)
                response.raise_for_status()
                entries = response.json().get("data", [])
                ordered = sorted(entries, key=lambda item: item.get("index", 0))
                vectors = [entry.get("embedding") for entry in ordered]
                if len(vectors) != len(texts) or any(not isinstance(v, list) for v in vectors):
                    raise RuntimeError("NVIDIA returned an incomplete embedding batch")
                return vectors
            except (httpx.HTTPError, ValueError, RuntimeError) as exc:
                last_error = exc
                if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code not in (408, 429, 500, 502, 503, 504):
                    raise RuntimeError(
                        f"NVIDIA embedding request failed ({exc.response.status_code}): {exc.response.text[:500]}"
                    ) from exc
                if attempt < 3:
                    retry_after = None
                    if isinstance(exc, httpx.HTTPStatusError):
                        retry_after = exc.response.headers.get("Retry-After")
                    try:
                        delay = min(float(retry_after), 20.0) if retry_after else 2**attempt
                    except ValueError:
                        delay = 2**attempt
                    time.sleep(delay)
        raise RuntimeError(f"NVIDIA embedding request failed after retries: {last_error}") from last_error

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        batch_size = settings.NVIDIA_EMBEDDING_BATCH_SIZE
        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            vectors.extend(self._embed(texts[start : start + batch_size], "passage"))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "query")[0]

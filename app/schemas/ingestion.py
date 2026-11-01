"""Pydantic schemas for the ingestion API."""

from pydantic import BaseModel, Field


class IngestRequest(BaseModel):
    """Request body for ingesting a single document."""

    source: str = Field(
        ...,
        description="Local PDF file path or publicly accessible article URL.",
        min_length=1,
    )


class IngestResponse(BaseModel):
    """Response body for an ingestion run."""

    source: str
    source_type: str
    title: str
    success: bool
    load_ok: bool
    load_error: str | None = None
    page_count: int | None = None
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
    source_document_uid: str | None = None
    source_key: str | None = None
    errors: list[str] = []
    warnings: list[str] = []


class IngestMultiRequest(BaseModel):
    """Request body for ingesting multiple documents."""

    sources: list[str] = Field(
        ...,
        min_length=1,
        description="List of local PDF file paths or publicly accessible article URLs.",
    )


class IngestMultiResponse(BaseModel):
    """Response body for a multi-document ingestion run."""

    results: list[IngestResponse]
    total: int
    succeeded: int
    failed: int


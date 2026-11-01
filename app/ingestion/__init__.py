"""Initial knowledge ingestion pipeline for the Preacher Clan Fitness Intelligence app.

The pipeline ingests fitness information from PDF documents and web articles,
extracts structured fitness knowledge, validates it against the approved
ontology, and persists it into Neo4j while preserving source provenance.

Stages (each modular and testable):
    1. document loading        (app.ingestion.document_loader)
    2. text extraction         (part of loading)
    3. text cleaning           (app.ingestion.pipeline)
    4. text chunking           (app.ingestion.text_splitter)
    5. LLM entity/rel extraction (app.ingestion.graph_extractor)
    6. validation/normalization (app.ingestion.graph_validator)
    7. entity deduplication    (app.ingestion.graph_persistence)
    8. graph persistence       (app.ingestion.graph_persistence)
    9. ingestion reporting     (app.ingestion.pipeline)
"""

from app.ingestion.pipeline import IngestionPipeline, IngestionResult

__all__ = ["IngestionPipeline", "IngestionResult"]

"""Unit tests for the ingestion pipeline orchestration (stages mocked)."""

import unittest
from unittest.mock import MagicMock

from app.ingestion.document_loader import LoadedDocument, LoadResult
from app.ingestion.graph_extractor import ExtractedGraph, ExtractedEntity, ExtractedRelationship
from app.ingestion.graph_validator import ValidationIssue
from app.ingestion.pipeline import IngestionPipeline, IngestionResult
from app.ingestion.text_splitter import TextChunk


class _StubValidator:
    def __init__(self, graph):
        self.graph = graph

    def validate(self, graph):
        return self.graph


class TestIngestionPipeline(unittest.TestCase):
    def _make_pipeline(self, load_result=None, chunks=None, extracted_graph=None,
                       validated_graph=None, persistence_result=None):
        loader = MagicMock()
        loader.load.return_value = load_result or LoadResult()

        splitter = MagicMock()
        splitter.split_with_source.return_value = chunks or []

        extractor = MagicMock()
        extractor.extract.return_value = extracted_graph or ExtractedGraph()

        validator = _StubValidator(validated_graph or type("VG", (), {
            "entities": [], "relationships": [],
            "rejected_entities": [], "rejected_relationships": [],
            "issues": [], "is_valid": True,
        })())

        persistence = MagicMock()
        persistence.persist.return_value = persistence_result or type("PR", (), {
            "entity_count": 0, "relationship_count": 0, "provenance_edges": 0,
            "source_document_uid": "uid-123", "source_key": "src-key",
            "errors": [],
        })()

        return IngestionPipeline(
            loader=loader, splitter=splitter, extractor=extractor,
            validator=validator, persistence=persistence,
        ), loader, splitter, extractor, persistence

    def test_ingest_success_populates_report(self):
        doc = LoadedDocument(
            text="The bench press targets the chest.",
            source_type="web", source="https://example.com/bench",
            title="Bench Press",
        )
        chunks = [TextChunk(chunk_id="c1", text="The bench press targets the chest.",
                            source_document="https://example.com/bench", chunk_index=0)]
        extracted = ExtractedGraph(
            entities=[ExtractedEntity(type="Exercise", name="Bench Press"),
                      ExtractedEntity(type="Muscle", name="Chest")],
            relationships=[ExtractedRelationship(
                type="TARGETS", source="Bench Press", target="Chest",
                source_type="Exercise", target_type="Muscle")],
        )
        validated = type("VG", (), {
            "entities": extracted.entities, "relationships": extracted.relationships,
            "rejected_entities": [], "rejected_relationships": [],
            "issues": [], "is_valid": True,
        })()
        persistence = type("PR", (), {
            "entity_count": 2, "relationship_count": 1, "provenance_edges": 2,
            "source_document_uid": "sd-uid", "source_key": "https://example.com/bench",
            "errors": [],
        })()

        pipeline, loader, splitter, extractor, pers = self._make_pipeline(
            load_result=LoadResult(document=doc),
            chunks=chunks,
            extracted_graph=extracted,
            validated_graph=validated,
            persistence_result=persistence,
        )

        result = pipeline.ingest("https://example.com/bench")

        self.assertTrue(result.success, result.errors)
        self.assertTrue(result.load_ok)
        self.assertEqual(result.source_type, "web")
        self.assertEqual(result.title, "Bench Press")
        self.assertEqual(result.chunk_count, 1)
        self.assertEqual(result.extracted_entities, 2)
        self.assertEqual(result.extracted_relationships, 1)
        self.assertEqual(result.validated_entities, 2)
        self.assertEqual(result.validated_relationships, 1)
        self.assertEqual(result.persisted_entities, 2)
        self.assertEqual(result.persisted_relationships, 1)
        self.assertEqual(result.provenance_edges, 2)
        self.assertEqual(result.source_document_uid, "sd-uid")
        loader.load.assert_called_once_with("https://example.com/bench")

    def test_load_failure_short_circuits(self):
        pipeline, loader, *_ = self._make_pipeline(
            load_result=LoadResult(error="boom"))
        result = pipeline.ingest("https://example.com/x")
        self.assertFalse(result.success)
        self.assertFalse(result.load_ok)
        self.assertEqual(result.load_error, "boom")
        self.assertEqual(result.chunk_count, 0)

    def test_empty_text_after_cleaning_reported(self):
        doc = LoadedDocument(
            text="   ", source_type="web", source="https://example.com/x",
            title="Empty",
        )
        pipeline, *_ = self._make_pipeline(load_result=LoadResult(document=doc))
        result = pipeline.ingest("https://example.com/x")
        self.assertTrue(result.load_ok)
        self.assertEqual(result.chunk_count, 0)
        self.assertTrue(any("no extractable text" in e.lower() for e in result.errors))

    def test_to_dict_is_serializable(self):
        result = IngestionResult(source="s", source_type="web", title="t")
        result.errors.append("err")
        d = result.to_dict()
        self.assertEqual(d["source"], "s")
        self.assertFalse(d["success"])
        self.assertEqual(d["errors"], ["err"])


if __name__ == "__main__":
    unittest.main()

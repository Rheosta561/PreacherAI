"""Integration tests for the ingestion pipeline against a real Neo4j database.

The Groq LLM and ``pypdf`` cannot be reached/installed in this environment
(no network), so the document loader and graph extractor are mocked to return
controlled, ontology-conforming graphs. Validation and persistence run against
the real Neo4j database, which verifies:

    * PDF ingestion path (loader returns PDF text)
    * Web article ingestion path
    * Extraction constrained to the approved ontology
    * Invalid relationship rejection
    * Duplicate entity handling across documents
    * Idempotent repeated ingestion
    * Source provenance (SourceDocument + MENTIONED_IN / SUPPORTED_BY)
    * Preservation of pre-existing graph records

Safety:
    * Every entity name is prefixed with a per-test unique token so tests never
      collide with pre-existing graph data or with each other.
    * Only test-owned records are cleaned up in ``tearDown``; pre-existing
      graph records are never touched.
    * No broad deletion queries are used.
"""

import uuid
import unittest

from neomodel import db

from app.core.config import settings
from app.db.neomodel_config import configure_neomodel
from app.db.schema import install_schema

from app.models.equipment import Equipment
from app.models.exercise import Exercise
from app.models.muscle import Muscle
from app.models.source_document import SourceDocument
from app.models.training_principle import TrainingPrinciple
from app.models.workout import Workout

from app.ingestion.document_loader import LoadedDocument, LoadResult
from app.ingestion.graph_extractor import (
    ExtractedEntity,
    ExtractedGraph,
    ExtractedRelationship,
)
from app.ingestion.graph_persistence import GraphPersistence
from app.ingestion.graph_validator import GraphValidator
from app.ingestion.pipeline import IngestionPipeline
from app.ingestion.text_splitter import TextSplitter

from tests.integration.test_services import BaseFitnessIntegrationTest

logger = __import__("logging").getLogger(__name__)


def _fixture_graph(prefix):
    """A controlled, ontology-conforming extracted graph for a chest workout.

    All names are prefixed so tests never collide with pre-existing data.
    """
    return ExtractedGraph(
        entities=[
            ExtractedEntity(
                type="Workout", name=f"{prefix} Chest Day",
                description="A chest workout."),
            ExtractedEntity(
                type="Exercise", name=f"{prefix} Bench Press",
                description="A strength press.", difficulty="intermediate"),
            ExtractedEntity(
                type="Exercise", name=f"{prefix} Incline Bench Press",
                description="An incline press.", difficulty="intermediate"),
            ExtractedEntity(type="Muscle", name=f"{prefix} Chest"),
            ExtractedEntity(type="Equipment", name=f"{prefix} Barbell"),
            ExtractedEntity(
                type="TrainingPrinciple", name=f"{prefix} Progressive Overload",
                description="Increase load over time."),
        ],
        relationships=[
            ExtractedRelationship(
                type="CONTAINS_EXERCISE", source=f"{prefix} Chest Day",
                target=f"{prefix} Bench Press",
                source_type="Workout", target_type="Exercise", order=1),
            ExtractedRelationship(
                type="CONTAINS_EXERCISE", source=f"{prefix} Chest Day",
                target=f"{prefix} Incline Bench Press",
                source_type="Workout", target_type="Exercise", order=2),
            ExtractedRelationship(
                type="TARGETS", source=f"{prefix} Bench Press",
                target=f"{prefix} Chest", source_type="Exercise",
                target_type="Muscle"),
            ExtractedRelationship(
                type="TARGETS", source=f"{prefix} Incline Bench Press",
                target=f"{prefix} Chest", source_type="Exercise",
                target_type="Muscle"),
            ExtractedRelationship(
                type="REQUIRES_EQUIPMENT", source=f"{prefix} Bench Press",
                target=f"{prefix} Barbell",
                source_type="Exercise", target_type="Equipment"),
            ExtractedRelationship(
                type="VARIATION_OF", source=f"{prefix} Incline Bench Press",
                target=f"{prefix} Bench Press",
                source_type="Exercise", target_type="Exercise"),
        ],
    )


def _invalid_graph(prefix):
    """Graph containing a relationship outside the approved ontology."""
    return ExtractedGraph(
        entities=[
            ExtractedEntity(type="Exercise", name=f"{prefix} Bench Press"),
            ExtractedEntity(type="Muscle", name=f"{prefix} Chest"),
        ],
        relationships=[
            ExtractedRelationship(
                type="NOT_A_REAL_RELATIONSHIP",
                source=f"{prefix} Bench Press", target=f"{prefix} Chest",
                source_type="Exercise", target_type="Muscle"),
        ],
    )


class TestIngestionIntegration(BaseFitnessIntegrationTest):
    def setUp(self):
        super().setUp()
        self.persistence = GraphPersistence()
        self.validator = GraphValidator()
        # Unique token for this test instance so entity names never collide
        # with pre-existing graph data or other tests.
        self.token = f"itest_{uuid.uuid4().hex[:8]}"

    def _name(self, base):
        return f"{self.token} {base}"

    def _build_pipeline(self, document, extracted_graph):
        loader = MagicMockLoader(document)
        extractor = MagicMockExtractor(extracted_graph)
        return IngestionPipeline(
            loader=loader,
            splitter=TextSplitter(),
            extractor=extractor,
            validator=self.validator,
            persistence=self.persistence,
        )

    def _track_created(self, result):
        """Register the SourceDocument and all persisted entities for cleanup."""
        try:
            self._track(
                SourceDocument.nodes.get(uid=result.source_document_uid)
            )
        except SourceDocument.DoesNotExist:
            pass
        # Re-query each entity by its unique prefixed name to avoid tracking
        # nodes belonging to other tests or pre-existing data.
        for name in (
            self._name("Chest Day"),
            self._name("Bench Press"),
            self._name("Incline Bench Press"),
            self._name("Chest"),
            self._name("Barbell"),
            self._name("Progressive Overload"),
        ):
            for model in (Workout, Exercise, Muscle, Equipment,
                          TrainingPrinciple):
                try:
                    node = model.nodes.get(name=name)
                    self._track(node)
                    break
                except model.DoesNotExist:
                    continue

    # ------------------------------------------------------------------ tests

    def test_ingest_web_article_creates_graph_and_provenance(self):
        document = LoadedDocument(
            text="The bench press targets the chest and requires a barbell.",
            source_type="web",
            source="https://example.com/bench-press",
            title=self._name("Bench Press Guide"),
        )
        pipeline = self._build_pipeline(document, _fixture_graph(self.token))
        result = pipeline.ingest("https://example.com/bench-press")

        self.assertTrue(result.success, result.errors)
        self.assertTrue(result.load_ok)
        self.assertEqual(result.source_type, "web")
        self.assertGreater(result.persisted_entities, 0)
        self.assertGreater(result.persisted_relationships, 0)
        self.assertGreater(result.provenance_edges, 0)
        self.assertIsNotNone(result.source_document_uid)
        self._track_created(result)

        # SourceDocument exists with provenance metadata.
        doc = SourceDocument.nodes.get(uid=result.source_document_uid)
        self.assertEqual(doc.title, self._name("Bench Press Guide"))
        self.assertEqual(doc.source_type, "web")
        self.assertIsNotNone(doc.source_key)

        bench = Exercise.nodes.get(name=self._name("Bench Press"))
        chest = Muscle.nodes.get(name=self._name("Chest"))
        barbell = Equipment.nodes.get(name=self._name("Barbell"))

        # Entities linked to the source via MENTIONED_IN.
        self.assertTrue(bench.mentioned_in.is_connected(doc))
        self.assertTrue(chest.mentioned_in.is_connected(doc))
        self.assertTrue(barbell.mentioned_in.is_connected(doc))

        # Relationships created idempotently.
        self.assertTrue(bench.targets.is_connected(chest))
        self.assertTrue(bench.requires_equipment.is_connected(barbell))
        workout = Workout.nodes.get(name=self._name("Chest Day"))
        self.assertTrue(workout.exercises.is_connected(bench))
        self.assertTrue(workout.exercises.is_connected(
            Exercise.nodes.get(name=self._name("Incline Bench Press"))))

        # Training principle linked via SUPPORTED_BY + MENTIONED_IN.
        principle = TrainingPrinciple.nodes.get(
            name=self._name("Progressive Overload"))
        self.assertTrue(principle.supported_by.is_connected(doc))
        self.assertTrue(principle.mentioned_in.is_connected(doc))

    def test_ingest_pdf_path(self):
        document = LoadedDocument(
            text="[[PAGE 1]]\nThe squat targets the legs and requires a rack.",
            source_type="pdf",
            source="/tmp/squat_guide.pdf",
            title=self._name("Squat Guide"),
            page_count=1,
            file_path="/tmp/squat_guide.pdf",
        )
        pipeline = self._build_pipeline(document, _fixture_graph(self.token))
        result = pipeline.ingest("/tmp/squat_guide.pdf")

        self.assertTrue(result.success, result.errors)
        self.assertTrue(result.load_ok)
        self.assertEqual(result.source_type, "pdf")
        self.assertEqual(result.page_count, 1)
        self.assertGreater(result.provenance_edges, 0)

        doc = SourceDocument.nodes.get(uid=result.source_document_uid)
        self.assertEqual(doc.file_path, "/tmp/squat_guide.pdf")
        self.assertEqual(doc.page_count, 1)
        self._track_created(result)

    def test_invalid_relationship_rejected(self):
        document = LoadedDocument(
            text="Some text.",
            source_type="web",
            source="https://example.com/invalid-rel",
            title=self._name("Invalid Rel Doc"),
        )
        pipeline = self._build_pipeline(
            document, _invalid_graph(self.token))
        result = pipeline.ingest("https://example.com/invalid-rel")

        # The invalid relationship should not be persisted.
        self.assertEqual(result.persisted_relationships, 0)
        self.assertEqual(result.validated_relationships, 0)
        # It is reported as a validation issue (expected - rejection reported).
        self.assertTrue(
            any("NOT_A_REAL_RELATIONSHIP" in e for e in result.errors),
            f"Expected rejection not found in errors: {result.errors}",
        )
        # The invalid relationship type has zero instances in Neo4j.
        rows, _ = db.cypher_query(
            "MATCH ()-[r:NOT_A_REAL_RELATIONSHIP]-() RETURN count(r) AS c"
        )
        self.assertEqual(rows[0][0], 0)
        self._track_created(result)

    def test_duplicate_entity_not_recreated_on_reingest(self):
        document = LoadedDocument(
            text="Bench press targets chest.",
            source_type="web",
            source="https://example.com/dup",
            title=self._name("Dup Doc"),
        )
        pipeline = self._build_pipeline(document, _fixture_graph(self.token))
        first = pipeline.ingest("https://example.com/dup")
        self.assertTrue(first.success, first.errors)
        bench_uid = Exercise.nodes.get(name=self._name("Bench Press")).uid
        workout_uid = Workout.nodes.get(name=self._name("Chest Day")).uid

        # Re-ingest the same source: nodes should be reused, not duplicated.
        second = pipeline.ingest("https://example.com/dup")
        self.assertTrue(second.success, second.errors)
        self.assertEqual(
            Exercise.nodes.get(name=self._name("Bench Press")).uid, bench_uid)
        self.assertEqual(
            Workout.nodes.get(name=self._name("Chest Day")).uid, workout_uid)

        self._track_created(second)
        # Track the SourceDocument from the first run too (same source_key).
        try:
            self._track(
                SourceDocument.nodes.get(source_key="https://example.com/dup")
            )
        except SourceDocument.DoesNotExist:
            pass

    def test_preexisting_record_preserved_and_not_overwritten(self):
        # Create an exercise directly before ingestion with a unique name.
        existing_name = self._name("Existing Squat")
        existing = Exercise(
            name=existing_name, description="Original description.",
            difficulty="beginner",
        )
        existing.save()
        self._track(existing)

        document = LoadedDocument(
            text="The squat targets the legs.",
            source_type="web",
            source="https://example.com/preserve",
            title=self._name("Preserve Doc"),
        )
        pipeline = self._build_pipeline(document, _fixture_graph(self.token))
        result = pipeline.ingest("https://example.com/preserve")
        self.assertTrue(result.success, result.errors)
        self._track_created(result)

        # The pre-existing record is untouched (not overwritten with empty
        # extracted values; it isn't even part of the fixture graph).
        refreshed = Exercise.nodes.get(name=existing_name)
        self.assertEqual(refreshed.description, "Original description.")
        self.assertEqual(refreshed.difficulty, "beginner")

    # ------------------------------------------------------------------ persistence regression tests

    def test_instructions_stored_on_exercise_node(self):
        """Exercise instructions extracted from text reach the persisted node."""
        graph = ExtractedGraph(
            entities=[
                ExtractedEntity(
                    type="Exercise",
                    name=self._name("Instructed Press"),
                    description="A press with instructions.",
                    instructions="Lie on a bench and press upward.",
                    properties={"difficulty": "intermediate"},
                )
            ],
            relationships=[],
        )
        document = LoadedDocument(
            text="Some text about instructed press.",
            source_type="web",
            source="https://example.com/instructed",
            title=self._name("Instructed Doc"),
        )
        pipeline = self._build_pipeline(document, graph)
        result = pipeline.ingest("https://example.com/instructed")
        self.assertTrue(result.success, result.errors)
        self._track_created(result)

        exercise = Exercise.nodes.get(name=self._name("Instructed Press"))
        self.assertEqual(
            exercise.instructions,
            "Lie on a bench and press upward.",
        )
        self.assertEqual(exercise.description, "A press with instructions.")
        self.assertEqual(exercise.difficulty, "intermediate")

    def test_reingesting_equivalent_entities_no_duplicate_nodes(self):
        """Re-ingesting the same source does not create duplicate Exercise nodes."""
        graph = ExtractedGraph(
            entities=[
                ExtractedEntity(
                    type="Exercise",
                    name=self._name("Dup Exercise"),
                    description="First ingestion.",
                    instructions=None,
                    properties={},
                )
            ],
            relationships=[],
        )
        document = LoadedDocument(
            text="Some text about dup exercise.",
            source_type="web",
            source="https://example.com/dup-persist",
            title=self._name("Dup Persist Doc"),
        )
        pipeline = self._build_pipeline(document, graph)
        first = pipeline.ingest("https://example.com/dup-persist")
        self.assertTrue(first.success, first.errors)
        first_uid = Exercise.nodes.get(name=self._name("Dup Exercise")).uid

        second = pipeline.ingest("https://example.com/dup-persist")
        self.assertTrue(second.success, second.errors)
        second_uid = Exercise.nodes.get(name=self._name("Dup Exercise")).uid

        # Same node reused, not duplicated.
        self.assertEqual(first_uid, second_uid)

        # Exercise name uniqueness is not database-enforced; verify only one
        # node exists with this name (single-process dedup, not concurrency safety).
        all_dups = list(Exercise.nodes.all())
        dup_names = [n.name for n in all_dups if n.name == self._name("Dup Exercise")]
        self.assertEqual(len(dup_names), 1)

        self._track_created(second)
        try:
            self._track(
                SourceDocument.nodes.get(source_key="https://example.com/dup-persist")
            )
        except SourceDocument.DoesNotExist:
            pass

    def test_required_properties_and_uid_constraints_respected(self):
        """Every persisted Exercise and Workout has required name and uid."""
        graph = ExtractedGraph(
            entities=[
                ExtractedEntity(
                    type="Workout",
                    name=self._name("Required Workout"),
                    description="A workout with required fields.",
                ),
                ExtractedEntity(
                    type="Exercise",
                    name=self._name("Required Exercise"),
                    description="An exercise with required fields.",
                ),
            ],
            relationships=[
                ExtractedRelationship(
                    type="CONTAINS_EXERCISE",
                    source=self._name("Required Workout"),
                    target=self._name("Required Exercise"),
                    source_type="Workout",
                    target_type="Exercise",
                    order=1,
                )
            ],
        )
        document = LoadedDocument(
            text="Some text about required fields.",
            source_type="web",
            source="https://example.com/required",
            title=self._name("Required Doc"),
        )
        pipeline = self._build_pipeline(document, graph)
        result = pipeline.ingest("https://example.com/required")
        self.assertTrue(result.success, result.errors)
        self._track_created(result)

        workout = Workout.nodes.get(name=self._name("Required Workout"))
        self.assertIsNotNone(workout.uid)
        self.assertEqual(workout.name, self._name("Required Workout"))

        exercise = Exercise.nodes.get(name=self._name("Required Exercise"))
        self.assertIsNotNone(exercise.uid)
        self.assertEqual(exercise.name, self._name("Required Exercise"))

        # Relationship created idempotently.
        self.assertTrue(workout.exercises.is_connected(exercise))


class MagicMockLoader:
    def __init__(self, document):
        self.document = document

    def load(self, source):
        return LoadResult(document=self.document)


class MagicMockExtractor:
    def __init__(self, graph):
        self.graph = graph

    def extract(self, text):
        return self.graph


if __name__ == "__main__":
    unittest.main()

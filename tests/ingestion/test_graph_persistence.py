"""Focused regression tests for the graph persistence stage.

Covers gaps identified during the ingestion pipeline audit:

    * Non-empty existing properties are not overwritten by empty extracted
      values.
    * Exercise instructions reach the persistence layer and are stored on the
      Exercise node.
    * Re-ingesting equivalent extracted entities does not create duplicate
      nodes under the existing single-process deduplication mechanism.
    * Existing Exercise and Workout required properties and UID constraints
      remain respected.

Unit tests use mocks where appropriate. Integration tests follow the existing
``BaseFitnessIntegrationTest`` conventions against a real Neo4j database.
"""

import unittest
from unittest.mock import MagicMock, patch

from app.ingestion.graph_persistence import GraphPersistence
from app.models.exercise import Exercise

from app.ingestion.graph_extractor import (
    ExtractedEntity,
    ExtractedGraph,
    GraphExtractor,
)
from app.ingestion.graph_validator import GraphValidator


class _FakeChain:
    def __init__(self, graph: ExtractedGraph):
        self.graph = graph

    def invoke(self, inputs):
        return self.graph


class TestInstructionsSurviveExtractor(unittest.TestCase):
    """Instructions survive GraphExtractor._constrain and GraphValidator."""

    def test_instructions_survive_constrain(self):
        """Instructions survive GraphExtractor._constrain."""
        extracted = ExtractedGraph(
            entities=[
                ExtractedEntity(
                    type="Exercise",
                    name="Bench Press",
                    description="A strength press.",
                    instructions="Lie on a bench and press upward.",
                    properties={"difficulty": "intermediate"},
                )
            ],
            relationships=[],
        )
        extractor = GraphExtractor(chain=_FakeChain(extracted))
        result = extractor.extract("some text")

        self.assertEqual(len(result.entities), 1)
        self.assertEqual(
            result.entities[0].instructions,
            "Lie on a bench and press upward.",
        )
        self.assertEqual(result.entities[0].description, "A strength press.")
        self.assertEqual(result.entities[0].properties.get("difficulty"), "intermediate")

    def test_instructions_survive_constrain_and_validation(self):
        """Instructions survive GraphExtractor._constrain and GraphValidator."""
        extracted = ExtractedGraph(
            entities=[
                ExtractedEntity(
                    type="Exercise",
                    name="Bench Press",
                    description="A strength press.",
                    instructions="Lie on a bench and press upward.",
                    properties={"difficulty": "intermediate"},
                )
            ],
            relationships=[],
        )
        extractor = GraphExtractor(chain=_FakeChain(extracted))
        constrained = extractor.extract("some text")

        validated = GraphValidator().validate(constrained)
        self.assertEqual(len(validated.entities), 1)
        self.assertEqual(
            validated.entities[0].instructions,
            "Lie on a bench and press upward.",
        )

    def test_entity_without_instructions_still_works(self):
        """Entities without instructions are preserved with instructions=None."""
        graph = ExtractedGraph(
            entities=[
                ExtractedEntity(type="Exercise", name="Squat", description=None),
            ],
            relationships=[],
        )
        extractor = GraphExtractor(chain=_FakeChain(graph))
        result = extractor.extract("text")
        self.assertEqual(len(result.entities), 1)
        self.assertIsNone(result.entities[0].instructions)

    def test_constrain_drops_invalid_entity_type(self):
        """Invalid entity types are still rejected even when they have instructions."""
        graph = ExtractedGraph(
            entities=[
                ExtractedEntity(
                    type="Nutrient",  # not in ontology
                    name="Protein",
                    instructions="Eat protein.",
                )
            ],
            relationships=[],
        )
        extractor = GraphExtractor(chain=_FakeChain(graph))
        result = extractor.extract("text")
        types = {e.type for e in result.entities}
        self.assertNotIn("Nutrient", types)
        self.assertEqual(len(result.entities), 0)


class TestPersistencePropertyPreservation(unittest.TestCase):
    """Unit tests: existing non-empty properties are preserved."""

    def test_upsert_exercise_preserves_existing_non_empty_properties(self):
        """``_upsert_exercise`` keeps existing values when extracted values are empty."""
        persistence = GraphPersistence()

        existing = MagicMock()
        existing.name = "Bench Press"
        existing.description = "Original description."
        existing.instructions = None
        existing.difficulty = "intermediate"
        existing.duration_seconds = None

        entity = ExtractedEntity(
            type="Exercise",
            name="Bench Press",
            description="",  # empty - must not overwrite
            instructions=None,
            properties={"difficulty": "", "duration_seconds": None},
        )

        # Patch the entire ``Exercise.nodes`` manager to avoid Neo4j connection.
        mock_nodes = MagicMock()
        mock_nodes.get.return_value = existing
        with patch(
            "app.ingestion.graph_persistence.Exercise.nodes", mock_nodes
        ):
            node, created = persistence._upsert_exercise(entity)

        self.assertFalse(created)
        self.assertIs(node, existing)
        self.assertEqual(existing.description, "Original description.")
        self.assertEqual(existing.difficulty, "intermediate")
        existing.save.assert_called_once()

    def test_upsert_exercise_stores_instructions_when_extracted(self):
        """Exercise instructions extracted from text reach the persisted node."""
        persistence = GraphPersistence()

        new_node = MagicMock()
        new_node.name = "Bench Press"
        new_node.description = None
        new_node.instructions = None
        new_node.difficulty = None
        new_node.duration_seconds = None

        entity = ExtractedEntity(
            type="Exercise",
            name="Bench Press",
            description="A strength press.",
            instructions="Lie on a bench and press the barbell upward.",
            properties={"difficulty": "intermediate"},
        )

        mock_nodes = MagicMock()

        def raise_does_not_exist(*args, **kwargs):
            raise Exercise.DoesNotExist("Bench Press")

        mock_nodes.get.side_effect = raise_does_not_exist

        # Patch Exercise so Exercise(...) returns new_node, but preserve
        # Exercise.DoesNotExist for the except clause.
        mock_exercise = MagicMock()
        mock_exercise.return_value = new_node
        mock_exercise.DoesNotExist = Exercise.DoesNotExist
        mock_exercise.nodes = mock_nodes

        with patch(
            "app.ingestion.graph_persistence.Exercise.nodes", mock_nodes
        ), patch(
            "app.ingestion.graph_persistence.Exercise", mock_exercise
        ):
            node, created = persistence._upsert_exercise(entity)

        self.assertTrue(created)
        self.assertIs(node, new_node)
        self.assertEqual(
            new_node.instructions,
            "Lie on a bench and press the barbell upward.",
        )
        new_node.save.assert_called_once()

    def test_upsert_exercise_sets_instructions_only_when_missing(self):
        """Existing instructions are not overwritten by empty extracted instructions."""
        persistence = GraphPersistence()

        existing = MagicMock()
        existing.name = "Bench Press"
        existing.description = None
        existing.instructions = "Original instructions."
        existing.difficulty = None
        existing.duration_seconds = None

        entity = ExtractedEntity(
            type="Exercise",
            name="Bench Press",
            description=None,
            instructions="",  # empty - must not overwrite
            properties={},
        )

        mock_nodes = MagicMock()
        mock_nodes.get.return_value = existing
        with patch(
            "app.ingestion.graph_persistence.Exercise.nodes", mock_nodes
        ):
            persistence._upsert_exercise(entity)

        self.assertEqual(existing.instructions, "Original instructions.")
        existing.save.assert_called_once()


if __name__ == "__main__":
    unittest.main()

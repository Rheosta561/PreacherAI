"""Unit tests for the graph validation and normalization stage."""

import unittest

from app.ingestion.graph_extractor import (
    ExtractedEntity,
    ExtractedGraph,
    ExtractedRelationship,
)
from app.ingestion.graph_validator import GraphValidator


class TestGraphValidator(unittest.TestCase):
    def test_keeps_valid_graph(self):
        graph = ExtractedGraph(
            entities=[
                ExtractedEntity(type="Exercise", name="Bench Press", description="A press."),
                ExtractedEntity(type="Muscle", name="Chest"),
            ],
            relationships=[
                ExtractedRelationship(
                    type="TARGETS",
                    source="Bench Press",
                    target="Chest",
                    source_type="Exercise",
                    target_type="Muscle",
                )
            ],
        )
        result = GraphValidator().validate(graph)
        self.assertTrue(result.is_valid)
        self.assertEqual(len(result.entities), 2)
        self.assertEqual(len(result.relationships), 1)
        self.assertEqual(len(result.rejected_entities), 0)

    def test_rejects_invalid_entity_type(self):
        graph = ExtractedGraph(
            entities=[ExtractedEntity(type="Food", name="Protein")]
        )
        result = GraphValidator().validate(graph)
        self.assertFalse(result.is_valid)
        self.assertEqual(len(result.entities), 0)
        self.assertEqual(len(result.rejected_entities), 1)
        self.assertTrue(any(i.code == "invalid_entity_type" for i in result.issues))

    def test_rejects_entity_without_name(self):
        graph = ExtractedGraph(
            entities=[ExtractedEntity(type="Exercise", name="")]
        )
        result = GraphValidator().validate(graph)
        self.assertEqual(len(result.entities), 0)
        self.assertEqual(len(result.rejected_entities), 1)

    def test_normalizes_entity_names(self):
        graph = ExtractedGraph(
            entities=[ExtractedEntity(type="Exercise", name="  bench press  ")]
        )
        result = GraphValidator().validate(graph)
        self.assertEqual(result.entities[0].name, "bench press")

    def test_deduplicates_entities_by_type_and_name(self):
        graph = ExtractedGraph(
            entities=[
                ExtractedEntity(type="Exercise", name="Bench Press", description="A press."),
                ExtractedEntity(type="Exercise", name="bench press"),
            ]
        )
        result = GraphValidator().validate(graph)
        self.assertEqual(len(result.entities), 1)
        self.assertEqual(result.entities[0].description, "A press.")
        self.assertTrue(any(i.code == "duplicate_entity" for i in result.issues))

    def test_rejects_invalid_relationship_type(self):
        graph = ExtractedGraph(
            entities=[
                ExtractedEntity(type="Exercise", name="Bench Press"),
                ExtractedEntity(type="Muscle", name="Chest"),
            ],
            relationships=[
                ExtractedRelationship(
                    type="INVALID_REL",
                    source="Bench Press",
                    target="Chest",
                    source_type="Exercise",
                    target_type="Muscle",
                )
            ],
        )
        result = GraphValidator().validate(graph)
        self.assertEqual(len(result.relationships), 0)
        self.assertEqual(len(result.rejected_relationships), 1)
        self.assertTrue(any(i.code == "invalid_relationship_type" for i in result.issues))

    def test_rejects_relationship_with_unknown_entity(self):
        graph = ExtractedGraph(
            entities=[ExtractedEntity(type="Exercise", name="Bench Press")],
            relationships=[
                ExtractedRelationship(
                    type="TARGETS",
                    source="Bench Press",
                    target="Ghost Muscle",
                    source_type="Exercise",
                    target_type="Muscle",
                )
            ],
        )
        result = GraphValidator().validate(graph)
        self.assertEqual(len(result.relationships), 0)
        self.assertFalse(result.is_valid)
        self.assertTrue(any(i.code in ("unknown_relationship_source", "unknown_relationship_target") for i in result.issues))

    def test_rejects_wrong_direction_relationship(self):
        # CONTAINS_EXERCISE must be Workout -> Exercise, not Exercise -> Workout.
        graph = ExtractedGraph(
            entities=[
                ExtractedEntity(type="Exercise", name="Bench Press"),
                ExtractedEntity(type="Workout", name="Chest Day"),
            ],
            relationships=[
                ExtractedRelationship(
                    type="CONTAINS_EXERCISE",
                    source="Bench Press",
                    target="Chest Day",
                    source_type="Exercise",
                    target_type="Workout",
                )
            ],
        )
        result = GraphValidator().validate(graph)
        self.assertEqual(len(result.relationships), 0)

    def test_strict_mode_rejects_missing_name_as_error(self):
        graph = ExtractedGraph(
            entities=[ExtractedEntity(type="Exercise", name="")]
        )
        result = GraphValidator(strict=True).validate(graph)
        self.assertFalse(result.is_valid)
        self.assertTrue(any(i.severity == "error" and i.code == "missing_entity_name" for i in result.issues))


if __name__ == "__main__":
    unittest.main()

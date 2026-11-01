"""Unit tests for the LLM graph extraction stage."""

import unittest
from unittest.mock import MagicMock

from app.ingestion.graph_extractor import (
    ENTITY_TYPES,
    RELATIONSHIP_TYPES,
    ExtractedEntity,
    ExtractedGraph,
    ExtractedRelationship,
    GraphExtractor,
)


class _FakeChain:
    def __init__(self, graph: ExtractedGraph):
        self.graph = graph
        self.invoked = False

    def invoke(self, inputs):
        self.invoked = True
        return self.graph


class TestGraphExtractorConstrainsToOntology(unittest.TestCase):
    def test_extract_returns_graph_from_chain(self):
        graph = ExtractedGraph(
            entities=[
                ExtractedEntity(type="Exercise", name="Bench Press", description="A press.")
            ],
            relationships=[],
        )
        extractor = GraphExtractor(chain=_FakeChain(graph))
        result = extractor.extract("some text about bench press")
        self.assertEqual(len(result.entities), 1)
        self.assertEqual(result.entities[0].name, "Bench Press")

    def test_empty_text_returns_empty_graph(self):
        extractor = GraphExtractor(chain=_FakeChain(ExtractedGraph()))
        result = extractor.extract("")
        self.assertEqual(result.entities, [])
        self.assertEqual(result.relationships, [])

    def test_drops_invalid_entity_type(self):
        graph = ExtractedGraph(
            entities=[
                ExtractedEntity(type="Exercise", name="Bench Press"),
                ExtractedEntity(type="Nutrient", name="Protein"),  # not allowed
            ],
            relationships=[],
        )
        extractor = GraphExtractor(chain=_FakeChain(graph))
        result = extractor.extract("text")
        types = {e.type for e in result.entities}
        self.assertIn("Exercise", types)
        self.assertNotIn("Nutrient", types)

    def test_deduplicates_entities_within_chunk(self):
        graph = ExtractedGraph(
            entities=[
                ExtractedEntity(type="Exercise", name="Bench Press"),
                ExtractedEntity(type="Exercise", name="Bench Press"),
            ],
            relationships=[],
        )
        extractor = GraphExtractor(chain=_FakeChain(graph))
        result = extractor.extract("text")
        self.assertEqual(len(result.entities), 1)

    def test_drops_relationship_outside_ontology(self):
        graph = ExtractedGraph(
            entities=[
                ExtractedEntity(type="Exercise", name="Bench Press"),
                ExtractedEntity(type="Muscle", name="Chest"),
            ],
            relationships=[
                ExtractedRelationship(
                    type="CONTAINS_EXERCISE",
                    source="Bench Press",
                    target="Chest",
                    source_type="Exercise",
                    target_type="Muscle",  # wrong direction for this type
                )
            ],
        )
        extractor = GraphExtractor(chain=_FakeChain(graph))
        result = extractor.extract("text")
        # The relationship type CONTAINS_EXERCISE expects Workout->Exercise,
        # so Exercise->Muscle is rejected.
        self.assertEqual(len(result.relationships), 0)

    def test_drops_relationship_referencing_missing_entity(self):
        graph = ExtractedGraph(
            entities=[ExtractedEntity(type="Exercise", name="Bench Press")],
            relationships=[
                ExtractedRelationship(
                    type="TARGETS",
                    source="Bench Press",
                    target="Nonexistent Muscle",
                    source_type="Exercise",
                    target_type="Muscle",
                )
            ],
        )
        extractor = GraphExtractor(chain=_FakeChain(graph))
        result = extractor.extract("text")
        self.assertEqual(len(result.relationships), 0)

    def test_keeps_valid_relationship(self):
        graph = ExtractedGraph(
            entities=[
                ExtractedEntity(type="Exercise", name="Bench Press"),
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
        extractor = GraphExtractor(chain=_FakeChain(graph))
        result = extractor.extract("text")
        self.assertEqual(len(result.relationships), 1)
        self.assertEqual(result.relationships[0].type, "TARGETS")

    def test_extraction_chain_receives_ontology(self):
        captured = {}

        class CapturingChain:
            def invoke(self, inputs):
                captured.update(inputs)
                return ExtractedGraph()

        extractor = GraphExtractor(chain=CapturingChain())
        extractor.extract("some text")
        self.assertIn("entity_types", captured)
        self.assertIn("relationship_types", captured)
        for et in ENTITY_TYPES:
            self.assertIn(et, captured["entity_types"])
        for rt in RELATIONSHIP_TYPES:
            self.assertIn(rt, captured["relationship_types"])

    def test_constrain_preserves_instructions(self):
        """Regression test: exercise instructions survive ontology constraint.

        The _constrain method previously dropped the ``instructions`` field when
        constructing constrained entities; this test verifies it is preserved.
        """
        graph = ExtractedGraph(
            entities=[
                ExtractedEntity(
                    type="Exercise",
                    name="Bench Press",
                    description="A strength press.",
                    instructions="Lie on a bench and press the barbell upward.",
                    properties={"difficulty": "intermediate"},
                )
            ],
            relationships=[],
        )
        extractor = GraphExtractor(chain=_FakeChain(graph))
        result = extractor.extract("some text about bench press")

        self.assertEqual(len(result.entities), 1)
        entity = result.entities[0]
        self.assertEqual(entity.name, "Bench Press")
        self.assertEqual(
            entity.instructions,
            "Lie on a bench and press the barbell upward.",
        )
        self.assertEqual(entity.description, "A strength press.")
        self.assertEqual(entity.properties.get("difficulty"), "intermediate")

    def test_constrain_drops_invalid_entity_type_preserving_instructions_check(self):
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


if __name__ == "__main__":
    unittest.main()

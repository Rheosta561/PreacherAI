"""LLM-based entity and relationship extraction stage.

Uses the project's configured Groq chat model (``app.llm.groq_client``) with
LangChain structured output to extract fitness knowledge from text, constrained
to the approved ontology:

Entities: Exercise, Workout, Muscle, Equipment, TrainingPrinciple
Relationships: CONTAINS_EXERCISE, TARGETS, REQUIRES_EQUIPMENT, VARIATION_OF

Provenance edges (MENTIONED_IN, SUPPORTED_BY) to SourceDocument are added by
the persistence stage, not invented here.

Only entities and relationships explicitly supported by the input text are
extracted. Medical claims, prescriptions, and unsupported relationships are not
invented.
"""

from __future__ import annotations

import logging
from typing import Optional

from pydantic import BaseModel, Field

from langchain_core.prompts import ChatPromptTemplate

from app.llm.groq_client import groq_llm

logger = logging.getLogger(__name__)

# Approved entity types.
ENTITY_TYPES = ("Exercise", "Workout", "Muscle", "Equipment", "TrainingPrinciple")

# Approved relationship types and their allowed direction (source -> target).
RELATIONSHIP_TYPES = {
    "CONTAINS_EXERCISE": ("Workout", "Exercise"),
    "TARGETS": ("Exercise", "Muscle"),
    "REQUIRES_EQUIPMENT": ("Exercise", "Equipment"),
    "VARIATION_OF": ("Exercise", "Exercise"),
}


class ExtractedEntity(BaseModel):
    """A single entity extracted from source text."""

    type: str = Field(
        description=f"Entity type. One of: {', '.join(ENTITY_TYPES)}."
    )
    name: str = Field(description="Canonical name of the entity.")
    description: Optional[str] = Field(
        default=None,
        description="Description or instructions when explicitly stated in the text.",
    )
    instructions: Optional[str] = Field(
        default=None,
        description="Exercise instructions when explicitly stated in the text.",
    )
    properties: dict = Field(
        default_factory=dict,
        description="Additional extracted properties (e.g. difficulty, equipment).",
    )


class ExtractedRelationship(BaseModel):
    """A single relationship between two extracted entities."""

    type: str = Field(description="Relationship type from the approved ontology.")
    source: str = Field(description="Name of the source entity.")
    target: str = Field(description="Name of the target entity.")
    source_type: str = Field(description="Type of the source entity.")
    target_type: str = Field(description="Type of the target entity.")
    order: Optional[int] = Field(
        default=None,
        description="Position within a sequence (e.g. exercise order in a workout) "
        "when explicitly stated in the text.",
    )


class ExtractedGraph(BaseModel):
    """The complete graph extracted from a chunk of text."""

    entities: list[ExtractedEntity] = Field(default_factory=list)
    relationships: list[ExtractedRelationship] = Field(default_factory=list)


_EXTRACTION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a knowledge-graph extraction assistant for a fitness "
            "application. Extract ONLY entities and relationships that are "
            "explicitly supported by the input text. Do not invent exercises, "
            "instructions, medical claims, training prescriptions, or "
            "relationships.\n\n"
            "Approved entity types: {entity_types}\n"
            "Approved relationships (source_type -> target_type):\n"
            "{relationship_types}\n\n"
            "For exercises, capture when explicitly available: canonical name, "
            "description/instructions, target muscles, equipment, difficulty, "
            "variations, and relevant training principles. For workouts, capture "
            "the name, included exercises and their order when stated, and "
            "relevant training principles.\n\n"
            "Return entities and relationships as a structured graph. Use exact, "
            "canonical names so the same real-world concept is named consistently "
            "across chunks. Do not include the source document itself as an "
            "entity; provenance is handled separately.\n\n"
            "Input text:\n{text}",
        ),
        ("human", "Extract the fitness knowledge graph from the text above."),
    ]
)

# Bind structured output so the LLM returns an ExtractedGraph instance.
_structured_llm = groq_llm.with_structured_output(ExtractedGraph)
_extraction_chain = _EXTRACTION_PROMPT | _structured_llm


class GraphExtractor:
    """Extracts a constrained fitness knowledge graph from text via the Groq LLM."""

    def __init__(self, chain=None) -> None:
        self.chain = chain or _extraction_chain

    def extract(self, text: str) -> ExtractedGraph:
        """Extract entities and relationships from ``text``.

        Returns an :class:`ExtractedGraph`. Extraction failures are surfaced as
        an empty graph with an error logged, so a single bad chunk does not
        abort the whole pipeline.
        """
        if not text or not text.strip():
            return ExtractedGraph()

        try:
            result: ExtractedGraph = self.chain.invoke(
                {
                    "text": text,
                    "entity_types": ", ".join(ENTITY_TYPES),
                    "relationship_types": "\n".join(
                        f"  - {rel}: {src} -> {tgt}"
                        for rel, (src, tgt) in RELATIONSHIP_TYPES.items()
                    ),
                }
            )
        except Exception:
            logger.exception("LLM graph extraction failed for a text chunk.")
            return ExtractedGraph()

        # Constrain and sanitize against the approved ontology.
        return self._constrain(result)

    async def aextract(self, text: str) -> ExtractedGraph:
        """Async extraction variant used by the HTTP ingestion pipeline."""
        if not text or not text.strip():
            return ExtractedGraph()
        try:
            result: ExtractedGraph = await self.chain.ainvoke(
                {
                    "text": text,
                    "entity_types": ", ".join(ENTITY_TYPES),
                    "relationship_types": "\n".join(
                        f"  - {rel}: {src} -> {tgt}"
                        for rel, (src, tgt) in RELATIONSHIP_TYPES.items()
                    ),
                }
            )
        except Exception:
            logger.exception("Async LLM graph extraction failed for a text chunk.")
            return ExtractedGraph()
        return self._constrain(result)

    def _constrain(self, graph: ExtractedGraph) -> ExtractedGraph:
        """Drop entities/relationships outside the approved ontology and
        normalize names."""
        valid_entities: list[ExtractedEntity] = []
        seen_names: set[tuple[str, str]] = set()

        for entity in graph.entities:
            entity_type = (entity.type or "").strip()
            name = (entity.name or "").strip()
            if not name or entity_type not in ENTITY_TYPES:
                continue
            key = (entity_type, name.lower())
            if key in seen_names:
                continue  # deduplicate within this chunk
            seen_names.add(key)
            valid_entities.append(
                ExtractedEntity(
                    type=entity_type,
                    name=name,
                    description=entity.description,
                    instructions=entity.instructions,
                    properties=dict(entity.properties or {}),
                )
            )

        # Index entities by (type, name) for relationship validation.
        entity_index = {(e.type, e.name): e for e in valid_entities}
        valid_relationships: list[ExtractedRelationship] = []
        seen_rels: set[tuple[str, str, str]] = set()

        for rel in graph.relationships:
            rel_type = (rel.type or "").strip()
            allowed = RELATIONSHIP_TYPES.get(rel_type)
            if not allowed:
                continue  # reject relationship types outside the ontology
            source_type, target_type = allowed
            source_key = (source_type, (rel.source or "").strip())
            target_key = (target_type, (rel.target or "").strip())
            if source_key not in entity_index or target_key not in entity_index:
                continue  # relationship references a missing/unsupported entity
            rel_key = (rel_type, source_key[1].lower(), target_key[1].lower())
            if rel_key in seen_rels:
                continue
            seen_rels.add(rel_key)
            valid_relationships.append(
                ExtractedRelationship(
                    type=rel_type,
                    source=source_key[1],
                    target=target_key[1],
                    source_type=source_type,
                    target_type=target_type,
                )
            )

        return ExtractedGraph(
            entities=valid_entities, relationships=valid_relationships
        )


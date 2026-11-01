"""Extraction validation and normalization stage.

Validates an extracted graph against the approved ontology, normalizes entity
names, rejects relationships that reference unknown entities or use disallowed
types, and flags entities missing required information. This stage is pure and
side-effect free, making it straightforward to unit test.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

from app.ingestion.graph_extractor import (
    ENTITY_TYPES,
    RELATIONSHIP_TYPES,
    ExtractedEntity,
    ExtractedGraph,
    ExtractedRelationship,
)

logger = logging.getLogger(__name__)

# Properties required (when present/non-empty) for each entity type to be
# considered a complete, valid extraction.
REQUIRED_BY_TYPE = {
    "Exercise": ("name",),
    "Workout": ("name",),
    "Muscle": ("name",),
    "Equipment": ("name",),
    "TrainingPrinciple": ("name",),
}


@dataclass
class ValidationIssue:
    """A single validation issue found during graph validation."""

    severity: str  # "error" or "warning"
    code: str
    message: str
    entity_type: Optional[str] = None
    entity_name: Optional[str] = None
    relationship_type: Optional[str] = None


@dataclass
class ValidatedGraph:
    """The result of validating an extracted graph.

    Attributes:
        entities: Normalized, valid entities.
        relationships: Valid relationships (references resolve to entities).
        issues: Non-fatal warnings and rejected-item records.
        rejected_entities: Entities dropped during validation.
        rejected_relationships: Relationships dropped during validation.
    """

    entities: list[ExtractedEntity] = field(default_factory=list)
    relationships: list[ExtractedRelationship] = field(default_factory=list)
    issues: list[ValidationIssue] = field(default_factory=list)
    rejected_entities: list[ExtractedEntity] = field(default_factory=list)
    rejected_relationships: list[ExtractedRelationship] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return not any(issue.severity == "error" for issue in self.issues)


class GraphValidator:
    """Validates and normalizes an extracted fitness knowledge graph."""

    def __init__(self, strict: bool = False) -> None:
        """Arguments:
            strict: When True, entities missing their required name are treated
                as errors; otherwise they are rejected with a warning.
        """
        self.strict = strict

    def validate(self, graph: ExtractedGraph) -> ValidatedGraph:
        """Validate ``graph`` against the ontology.

        - Rejects entities with empty/missing names.
        - Rejects entity types outside the ontology.
        - Rejects relationship types outside the ontology.
        - Rejects relationships referencing unknown entities.
        - Normalizes entity names (stripped, internal whitespace collapsed).
        - Deduplicates entities by (type, normalized name).
        """
        result = ValidatedGraph()

        # --- Validate and normalize entities ---
        entity_index: dict[tuple[str, str], ExtractedEntity] = {}
        for entity in graph.entities:
            issues = self._validate_entity(entity)
            if issues:
                result.issues.extend(issues)
                result.rejected_entities.append(entity)
                continue

            normalized = self._normalize_entity(entity)
            key = (normalized.type, normalized.name.lower())
            if key in entity_index:
                # Duplicate within the same graph: keep the richer one.
                existing = entity_index[key]
                merged = self._merge_entities(existing, normalized)
                entity_index[key] = merged
                result.issues.append(
                    ValidationIssue(
                        severity="warning",
                        code="duplicate_entity",
                        message=f"Duplicate {normalized.type} '{normalized.name}' "
                        f"merged within the same extraction.",
                        entity_type=normalized.type,
                        entity_name=normalized.name,
                    )
                )
            else:
                entity_index[key] = normalized

        result.entities = list(entity_index.values())

        # --- Validate relationships ---
        for rel in graph.relationships:
            rel_issues = self._validate_relationship(rel, entity_index)
            if rel_issues:
                result.issues.extend(rel_issues)
                result.rejected_relationships.append(rel)
                continue
            result.relationships.append(rel)

        if result.rejected_entities or result.rejected_relationships:
            logger.info(
                "Graph validation: %d entities, %d relationships kept; "
                "%d entities, %d relationships rejected.",
                len(result.entities),
                len(result.relationships),
                len(result.rejected_entities),
                len(result.rejected_relationships),
            )

        return result

    # ------------------------------------------------------------------ entity validation

    def _validate_entity(
        self, entity: ExtractedEntity
    ) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []
        entity_type = (entity.type or "").strip()
        name = (entity.name or "").strip()

        if entity_type not in ENTITY_TYPES:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="invalid_entity_type",
                    message=(
                        f"Entity type '{entity_type}' is not in the approved "
                        f"ontology: {', '.join(ENTITY_TYPES)}."
                    ),
                    entity_type=entity_type,
                    entity_name=name or None,
                )
            )
            return issues

        if not name:
            if self.strict:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="missing_entity_name",
                        message=f"{entity_type} entity is missing a name.",
                        entity_type=entity_type,
                    )
                )
            else:
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        code="missing_entity_name",
                        message=f"{entity_type} entity is missing a name; rejected.",
                        entity_type=entity_type,
                    )
                )
            return issues

        # Required-property checks (name is the only required one across types).
        required = REQUIRED_BY_TYPE.get(entity_type, ())
        for field_name in required:
            value = getattr(entity, field_name, None) or entity.properties.get(
                field_name
            )
            if not value:
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        code="missing_required_property",
                        message=(
                            f"{entity_type} '{name}' is missing required property "
                            f"'{field_name}'."
                        ),
                        entity_type=entity_type,
                        entity_name=name,
                    )
                )
        return issues

    def _validate_relationship(
        self,
        rel: ExtractedRelationship,
        entity_index: dict[tuple[str, str], ExtractedEntity],
    ) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []
        rel_type = (rel.type or "").strip()
        allowed = RELATIONSHIP_TYPES.get(rel_type)

        if not allowed:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="invalid_relationship_type",
                    message=(
                        f"Relationship type '{rel_type}' is not in the approved "
                        f"ontology: {', '.join(RELATIONSHIP_TYPES)}."
                    ),
                    relationship_type=rel_type,
                )
            )
            return issues

        source_type, target_type = allowed
        source_name = (rel.source or "").strip()
        target_name = (rel.target or "").strip()

        # Entity index keys use (type, name.lower()) for case-insensitive
        # matching, so look up the same way.
        if (source_type, source_name.lower()) not in entity_index:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="unknown_relationship_source",
                    message=(
                        f"Relationship '{rel_type}' references unknown source "
                        f"entity '{source_name}' ({source_type})."
                    ),
                    relationship_type=rel_type,
                    entity_type=source_type,
                    entity_name=source_name or None,
                )
            )
        if (target_type, target_name.lower()) not in entity_index:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="unknown_relationship_target",
                    message=(
                        f"Relationship '{rel_type}' references unknown target "
                        f"entity '{target_name}' ({target_type})."
                    ),
                    relationship_type=rel_type,
                    entity_type=target_type,
                    entity_name=target_name or None,
                )
            )
        return issues

    # ------------------------------------------------------------------ normalization

    @staticmethod
    def _normalize_entity(entity: ExtractedEntity) -> ExtractedEntity:
        name = re_sub_spaces((entity.name or "").strip())
        description = entity.description
        if description:
            description = re_sub_spaces(description.strip())
        return ExtractedEntity(
            type=entity.type,
            name=name,
            description=description,
            instructions=entity.instructions,
            properties=dict(entity.properties or {}),
        )

    @staticmethod
    def _merge_entities(
        existing: ExtractedEntity, incoming: ExtractedEntity
    ) -> ExtractedEntity:
        """Keep the entity with more populated properties/description."""
        existing_score = bool(existing.description) + len(existing.properties)
        incoming_score = bool(incoming.description) + len(incoming.properties)
        if incoming_score > existing_score:
            return incoming
        return existing


def re_sub_spaces(value: str) -> str:
    """Collapse internal whitespace in ``value`` to single spaces."""
    import re

    return re.sub(r"\s+", " ", value).strip()


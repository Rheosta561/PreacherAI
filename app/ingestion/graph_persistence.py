"""Graph persistence stage of the ingestion pipeline.

Persists validated fitness knowledge into Neo4j using the existing Neomodel
models (``Exercise``, ``Workout``) plus the new ontology models
(``Muscle``, ``Equipment``, ``TrainingPrinciple``, ``SourceDocument``).

Responsibilities:
    * Create or reuse a ``SourceDocument`` node for the ingested source.
    * Reuse existing ``Exercise``/``Workout`` nodes where the canonical name
      matches; create new ones only when absent.
    * Create ``Muscle``, ``Equipment`` and ``TrainingPrinciple`` nodes
      deduplicated by name.
    * Create relationships idempotently (Neomodel ``connect`` uses ``MERGE``):
        - ``CONTAINS_EXERCISE`` (Workout -> Exercise, optional order)
        - ``TARGETS`` (Exercise -> Muscle)
        - ``REQUIRES_EQUIPMENT`` (Exercise -> Equipment)
        - ``VARIATION_OF`` (Exercise -> Exercise)
    * Preserve source provenance by connecting every extracted entity to the
      ``SourceDocument`` via ``MENTIONED_IN`` (and ``TrainingPrinciple`` via
      ``SUPPORTED_BY``).
    * Never overwrite valid existing properties with missing/empty values.
    * Never delete existing graph data.

This module is intentionally independent of document loading and LLM
extraction; it accepts a validated graph and a source document.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Optional

from app.core.config import settings
from app.db.neomodel_config import configure_neomodel
from app.models.equipment import Equipment
from app.models.exercise import Exercise
from app.models.muscle import Muscle
from app.models.source_document import SourceDocument
from app.models.training_principle import TrainingPrinciple
from app.models.workout import Workout, WorkoutExercise

logger = logging.getLogger(__name__)

# Entity types that support a MENTIONED_IN provenance edge to SourceDocument.
MENTIONED_ENTITY_TYPES = {"Exercise", "Workout", "Muscle", "Equipment", "TrainingPrinciple"}


@dataclass
class PersistedEntity:
    """A node that was created or reused during persistence."""

    type: str
    name: str
    uid: str
    created: bool


@dataclass
class PersistedRelationship:
    """A relationship that was created or merged during persistence."""

    type: str
    source_type: str
    source_name: str
    target_type: str
    target_name: str


@dataclass
class PersistenceResult:
    """Outcome of a persistence run."""

    source_document_uid: str
    source_key: str
    entities: list[PersistedEntity] = field(default_factory=list)
    relationships: list[PersistedRelationship] = field(default_factory=list)
    provenance_edges: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def entity_count(self) -> int:
        return len(self.entities)

    @property
    def relationship_count(self) -> int:
        return len(self.relationships)


class GraphPersistence:
    """Persists a validated fitness graph into Neo4j idempotently."""

    def persist(
        self,
        validated_graph,
        source_document,
    ) -> PersistenceResult:
        """Persist ``validated_graph`` under ``source_document``.

        Arguments:
            validated_graph: A :class:`app.ingestion.graph_validator.ValidatedGraph`.
            source_document: A :class:`app.ingestion.document_loader.LoadedDocument`.

        Returns:
            A :class:`PersistenceResult` describing what was created/reused.
        """
        configure_neomodel()

        result = PersistenceResult(
            source_document_uid="", source_key=self._source_key(source_document)
        )

        # --- 1. SourceDocument node (dedup by source_key) ---
        source_doc_node = self._get_or_create_source_document(source_document, result)
        if source_doc_node is None:
            result.errors.append("Could not create or resolve SourceDocument node.")
            return result
        result.source_document_uid = source_doc_node.uid

        # --- 2. Entities: create or reuse, then wire provenance ---
        entity_nodes: dict[tuple[str, str], object] = {}
        for entity in validated_graph.entities:
            try:
                node, created = self._upsert_entity(entity)
            except Exception as exc:  # one bad entity must not abort the run
                logger.exception("Failed to persist entity %r", entity.name)
                result.errors.append(f"Entity '{entity.name}': {exc}")
                continue

            entity_nodes[(entity.type, entity.name)] = node
            result.entities.append(
                PersistedEntity(
                    type=entity.type,
                    name=entity.name,
                    uid=node.uid,
                    created=created,
                )
            )

            # --- 3. Provenance: MENTIONED_IN (+ SUPPORTED_BY for principles) ---
            try:
                self._connect_provenance(node, entity.type, source_doc_node)
                result.provenance_edges += 1
                if entity.type == "TrainingPrinciple":
                    self._connect_supported_by(node, source_doc_node)
                    result.provenance_edges += 1
            except Exception as exc:  # pragma: no cover - defensive
                logger.exception("Failed to wire provenance for %r", entity.name)
                result.errors.append(
                    f"Provenance for '{entity.name}': {exc}"
                )

        # --- 4. Relationships (idempotent MERGE via connect) ---
        for rel in validated_graph.relationships:
            try:
                self._connect_relationship(rel, entity_nodes, source_doc_node)
                result.relationships.append(
                    PersistedRelationship(
                        type=rel.type,
                        source_type=rel.source_type,
                        source_name=rel.source,
                        target_type=rel.target_type,
                        target_name=rel.target,
                    )
                )
            except Exception as exc:  # pragma: no cover - defensive
                logger.exception("Failed to persist relationship %r", rel.type)
                result.errors.append(f"Relationship '{rel.type}': {exc}")

        logger.info(
            "Ingestion persistence complete for source '%s': %d entities, "
            "%d relationships, %d provenance edges.",
            result.source_key,
            result.entity_count,
            result.relationship_count,
            result.provenance_edges,
        )
        return result

    # ------------------------------------------------------------------ source document

    @staticmethod
    def _source_key(source_document) -> str:
        """Deterministic key for a source document."""
        if source_document.source_type == "web" and source_document.source_url:
            return source_document.source_url
        if source_document.file_path:
            return source_document.file_path
        return source_document.source

    def _get_or_create_source_document(
        self, source_document, result: PersistenceResult
    ):
        source_key = self._source_key(source_document)
        try:
            return SourceDocument.nodes.get(source_key=source_key)
        except SourceDocument.DoesNotExist:
            pass

        metadata = dict(source_document.metadata or {})
        if source_document.page_count is not None:
            metadata["page_count"] = source_document.page_count

        node = SourceDocument(
            title=source_document.title or source_key,
            source_type=source_document.source_type,
            source_url=source_document.source_url or None,
            file_path=source_document.file_path or None,
            source_key=source_key,
            page_count=source_document.page_count,
            metadata=json.dumps(metadata, default=str),
        )
        try:
            node.save()
            logger.info("Created SourceDocument node (key=%s).", source_key)
        except Exception:
            # Another process/ingestion may have created it concurrently.
            try:
                return SourceDocument.nodes.get(source_key=source_key)
            except SourceDocument.DoesNotExist:
                raise
        return node

    # ------------------------------------------------------------------ entities

    def _upsert_entity(self, entity):
        """Get an existing node by canonical name or create a new one.

        Existing non-empty properties are never overwritten with empty values.
        Returns ``(node, created)``.
        """
        entity_type = entity.type
        name = entity.name

        if entity_type == "Exercise":
            return self._upsert_exercise(entity)
        if entity_type == "Workout":
            return self._upsert_workout(entity)
        if entity_type == "Muscle":
            return self._upsert_named_node(Muscle, name)
        if entity_type == "Equipment":
            return self._upsert_named_node(Equipment, name)
        if entity_type == "TrainingPrinciple":
            return self._upsert_training_principle(entity)

        raise ValueError(f"Unsupported entity type: {entity_type}")

    def _upsert_exercise(self, entity):
        node = None
        try:
            node = Exercise.nodes.get(name=entity.name)
            created = False
        except Exercise.DoesNotExist:
            node = Exercise(name=entity.name)
            created = True

        updates = {}
        if entity.description:
            updates["description"] = entity.description
        if entity.instructions:
            updates["instructions"] = entity.instructions
        if entity.properties.get("difficulty"):
            updates["difficulty"] = entity.properties["difficulty"]
        # duration_seconds is intentionally not set from extraction unless
        # explicitly provided; avoid fabricating values.
        if entity.properties.get("duration_seconds") is not None:
            updates["duration_seconds"] = entity.properties["duration_seconds"]

        for key, value in updates.items():
            # Never overwrite a valid existing value with an empty one.
            existing = getattr(node, key, None)
            if value and not existing:
                setattr(node, key, value)

        node.save()
        return node, created

    def _upsert_workout(self, entity):
        node = None
        try:
            node = Workout.nodes.get(name=entity.name)
            created = False
        except Workout.DoesNotExist:
            node = Workout(name=entity.name)
            created = True

        if entity.description and not node.description:
            node.description = entity.description
        node.save()
        return node, created

    @staticmethod
    def _upsert_named_node(model, name):
        node = None
        try:
            node = model.nodes.get(name=name)
            created = False
        except model.DoesNotExist:
            node = model(name=name)
            created = True
        node.save()
        return node, created

    def _upsert_training_principle(self, entity):
        node = None
        try:
            node = TrainingPrinciple.nodes.get(name=entity.name)
            created = False
        except TrainingPrinciple.DoesNotExist:
            node = TrainingPrinciple(name=entity.name)
            created = True

        if entity.description and not node.description:
            node.description = entity.description
        node.save()
        return node, created

    # ------------------------------------------------------------------ relationships

    def _connect_relationship(self, rel, entity_nodes, source_doc_node):
        source_key = (rel.source_type, rel.source)
        target_key = (rel.target_type, rel.target)

        source_node = entity_nodes.get(source_key)
        target_node = entity_nodes.get(target_key)
        if source_node is None or target_node is None:
            raise ValueError(
                f"Relationship '{rel.type}' references unresolved entity: "
                f"{source_key} -> {target_key}"
            )

        if rel.type == "CONTAINS_EXERCISE":
            properties = {"order": rel.order} if rel.order is not None else None
            source_node.exercises.connect(target_node, properties)
        elif rel.type == "TARGETS":
            source_node.targets.connect(target_node)
        elif rel.type == "REQUIRES_EQUIPMENT":
            source_node.requires_equipment.connect(target_node)
        elif rel.type == "VARIATION_OF":
            source_node.variation_of.connect(target_node)
        else:
            raise ValueError(f"Unsupported relationship type: {rel.type}")

    # ------------------------------------------------------------------ provenance

    @staticmethod
    def _connect_provenance(node, entity_type, source_doc_node):
        if entity_type not in MENTIONED_ENTITY_TYPES:
            return
        # Every entity node type defines mentioned_in -> SourceDocument.
        mentioned_rel = getattr(node, "mentioned_in", None)
        if mentioned_rel is None:
            raise AttributeError(
                f"{entity_type} model has no 'mentioned_in' relationship."
            )
        mentioned_rel.connect(source_doc_node)

    @staticmethod
    def _connect_supported_by(node, source_doc_node):
        if not isinstance(node, TrainingPrinciple):
            return
        node.supported_by.connect(source_doc_node)


"""Neomodel node model for a ``TrainingPrinciple``.

Training principles link to the documents that support them via
``SUPPORTED_BY``.
"""

from neomodel import RelationshipTo, StringProperty, StructuredNode, UniqueIdProperty

from app.models.source_document import SourceDocument


class TrainingPrinciple(StructuredNode):
    """TrainingPrinciple node representing a guiding training principle."""

    uid = UniqueIdProperty()
    name = StringProperty(required=True, unique_index=True)
    description = StringProperty()
    mentioned_in = RelationshipTo(SourceDocument, "MENTIONED_IN")
    supported_by = RelationshipTo(SourceDocument, "SUPPORTED_BY")


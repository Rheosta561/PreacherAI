"""Neomodel node model for a piece of ``Equipment``.

Exercises link to equipment they require via the ``REQUIRES_EQUIPMENT``
relationship.
"""

from neomodel import RelationshipTo, StringProperty, StructuredNode, UniqueIdProperty

from app.models.source_document import SourceDocument


class Equipment(StructuredNode):
    """Equipment node representing a tool or apparatus used in exercise."""

    uid = UniqueIdProperty()
    name = StringProperty(required=True, unique_index=True)
    mentioned_in = RelationshipTo(SourceDocument, "MENTIONED_IN")


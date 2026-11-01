"""Neomodel node model for a ``Muscle``.

Extends the initial fitness ontology so exercises can be linked to the
muscles they target via the ``TARGETS`` relationship.
"""

from neomodel import RelationshipTo, StringProperty, StructuredNode, UniqueIdProperty

from app.models.source_document import SourceDocument


class Muscle(StructuredNode):
    """Muscle node representing an anatomical muscle or muscle group."""

    uid = UniqueIdProperty()
    name = StringProperty(required=True, unique_index=True)
    mentioned_in = RelationshipTo(SourceDocument, "MENTIONED_IN")


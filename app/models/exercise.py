from neomodel import (
    IntegerProperty,
    RelationshipTo,
    StringProperty,
    StructuredNode,
    UniqueIdProperty,
)

from app.models.equipment import Equipment
from app.models.muscle import Muscle
from app.models.source_document import SourceDocument


class Exercise(StructuredNode):
    """Exercise node representing a physical exercise."""

    uid = UniqueIdProperty()
    name = StringProperty(required=True)
    description = StringProperty()
    instructions = StringProperty()
    muscle_group = StringProperty()
    equipment = StringProperty()
    difficulty = StringProperty()
    duration_seconds = IntegerProperty()

    targets = RelationshipTo(Muscle, "TARGETS")
    requires_equipment = RelationshipTo(Equipment, "REQUIRES_EQUIPMENT")
    variation_of = RelationshipTo("Exercise", "VARIATION_OF")
    mentioned_in = RelationshipTo(SourceDocument, "MENTIONED_IN")


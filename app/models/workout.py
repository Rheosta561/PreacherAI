from neomodel import RelationshipTo, StringProperty, StructuredNode, UniqueIdProperty

from app.models.exercise import Exercise


class Workout(StructuredNode):
    """Workout node representing a collection of exercises."""

    uid = UniqueIdProperty()
    name = StringProperty(required=True)
    description = StringProperty()

    exercises = RelationshipTo(Exercise, "CONTAINS_EXERCISE")

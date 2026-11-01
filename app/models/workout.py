from neomodel import (
    IntegerProperty,
    RelationshipTo,
    StringProperty,
    StructuredNode,
    StructuredRel,
    UniqueIdProperty,
)

from app.models.exercise import Exercise
from app.models.source_document import SourceDocument


class WorkoutExercise(StructuredRel):
    """Relationship model for ``Workout -> Exercise`` (``CONTAINS_EXERCISE``).

    Stores the position of the exercise within the workout when the order is
    explicitly stated in the source.
    """

    order = IntegerProperty()


class Workout(StructuredNode):
    """Workout node representing a collection of exercises."""

    uid = UniqueIdProperty()
    name = StringProperty(required=True)
    description = StringProperty()

    exercises = RelationshipTo(
        Exercise, "CONTAINS_EXERCISE", model=WorkoutExercise
    )
    mentioned_in = RelationshipTo(SourceDocument, "MENTIONED_IN")


from neomodel import IntegerProperty, StringProperty, StructuredNode, UniqueIdProperty


class Exercise(StructuredNode):
    """Exercise node representing a physical exercise."""

    uid = UniqueIdProperty()
    name = StringProperty(required=True)
    description = StringProperty()
    muscle_group = StringProperty()
    equipment = StringProperty()
    difficulty = StringProperty()
    duration_seconds = IntegerProperty()

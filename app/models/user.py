from neomodel import EmailProperty, StringProperty, StructuredNode, UniqueIdProperty


class User(StructuredNode):
    """User node representing a person in the Preacher Clan Fitness app."""

    uid = UniqueIdProperty()
    name = StringProperty(required=True)
    email = EmailProperty(required=True, unique_index=True)

"""Neomodel node model for a ``SourceDocument``.

Represents a document (PDF or web article) from which fitness knowledge was
ingested. Extracted entities connect to it through ``MENTIONED_IN`` so every
fact remains traceable to its source.
"""

from neomodel import (
    IntegerProperty,
    StringProperty,
    StructuredNode,
    UniqueIdProperty,
)


class SourceDocument(StructuredNode):
    """SourceDocument node representing an ingested PDF or web article."""

    uid = UniqueIdProperty()
    title = StringProperty(required=True)
    source_type = StringProperty(required=True)  # "pdf" or "web"
    source_url = StringProperty()  # set for web articles
    file_path = StringProperty()  # set for PDF documents
    source_key = StringProperty(required=True, unique_index=True)
    page_count = IntegerProperty()
    metadata = StringProperty()  # JSON-serialized source metadata


"""CRUD repository for the ``Exercise`` node model."""

from app.models.exercise import Exercise
from app.repositories import BaseRepository


class ExerciseRepository(BaseRepository[Exercise]):
    """Repository for ``Exercise`` nodes.

    Inherits ``create``/``get_by_uid``/``get_all``/``update``/``delete`` from
    :class:`BaseRepository`. Uniqueness of ``uid`` is enforced by Neo4j
    constraints and reported as :class:`~app.repositories.ConflictError`.
    """

    model = Exercise

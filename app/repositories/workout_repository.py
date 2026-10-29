"""CRUD repository for the ``Workout`` node model."""

from app.models.workout import Workout
from app.repositories import BaseRepository


class WorkoutRepository(BaseRepository[Workout]):
    """Repository for ``Workout`` nodes.

    Inherits ``create``/``get_by_uid``/``get_all``/``update``/``delete`` from
    :class:`BaseRepository`. Uniqueness of ``uid`` is enforced by Neo4j
    constraints and reported as :class:`~app.repositories.ConflictError`.
    The ``exercises`` relationship is not managed by these CRUD methods.
    """

    model = Workout

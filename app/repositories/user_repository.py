"""CRUD repository for the ``User`` node model."""

from app.models.user import User
from app.repositories import BaseRepository


class UserRepository(BaseRepository[User]):
    """Repository for ``User`` nodes.

    Inherits ``create``/``get_by_uid``/``get_all``/``update``/``delete`` from
    :class:`BaseRepository`. Uniqueness of ``email`` (and ``uid``) is enforced
    by Neo4j constraints and reported as :class:`~app.repositories.ConflictError`.
    """

    model = User

"""Service layer for ``User`` nodes.

Coordinates user-related business operations and delegates persistence to
:class:`~app.repositories.user_repository.UserRepository`.
"""

import logging
from typing import Any

from app.models.user import User
from app.repositories import UserRepository

logger = logging.getLogger(__name__)


class UserService:
    """Service for ``User`` nodes.

    Provides thin CRUD coordination for users. All database access and
    validation live in the repository layer; this service only delegates to
    :class:`UserRepository`.
    """

    def __init__(self, repository: UserRepository | None = None) -> None:
        self.repository = repository or UserRepository()

    def create_user(self, data: dict[str, Any]) -> User:
        """Create and persist a new user from ``data``.

        Delegates to :meth:`UserRepository.create`, which validates the input
        and reports uniqueness violations (e.g. duplicate email) as
        :class:`~app.repositories.ConflictError`.
        """
        return self.repository.create(data)

    def get_user_by_uid(self, uid: str) -> User:
        """Retrieve a user by its application-level UID.

        Raises :class:`~app.repositories.NotFoundError` when no user matches
        ``uid``. Raises :class:`~app.repositories.ValidationError` when
        ``uid`` is not a non-empty string.
        """
        return self.repository.get_by_uid(uid)

    def list_users(self) -> list[User]:
        """Retrieve all users."""
        return self.repository.get_all()

    def update_user(self, uid: str, data: dict[str, Any]) -> User:
        """Update an existing user identified by ``uid`` with ``data``.

        Delegates to :meth:`UserRepository.update`, which raises
        :class:`~app.repositories.NotFoundError` when the user is missing.
        """
        return self.repository.update(uid, data)

    def delete_user(self, uid: str) -> bool:
        """Delete the user identified by ``uid``.

        Returns ``True`` when the user was deleted. Raises
        :class:`~app.repositories.NotFoundError` when the user is missing.
        """
        return self.repository.delete(uid)

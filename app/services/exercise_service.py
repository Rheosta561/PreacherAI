"""Service layer for ``Exercise`` nodes.

Coordinates exercise-related business operations and delegates persistence to
:class:`~app.repositories.exercise_repository.ExerciseRepository`.
"""

import logging
from typing import Any

from app.models.exercise import Exercise
from app.repositories import ExerciseRepository

logger = logging.getLogger(__name__)


class ExerciseService:
    """Service for ``Exercise`` nodes.

    Provides thin CRUD coordination for exercises. All database access and
    validation live in the repository layer; this service only delegates to
    :class:`ExerciseRepository`.
    """

    def __init__(self, repository: ExerciseRepository | None = None) -> None:
        self.repository = repository or ExerciseRepository()

    def create_exercise(self, data: dict[str, Any]) -> Exercise:
        """Create and persist a new exercise from ``data``.

        Delegates to :meth:`ExerciseRepository.create`, which validates the
        input and reports uniqueness violations as
        :class:`~app.repositories.ConflictError`.
        """
        return self.repository.create(data)

    def get_exercise_by_uid(self, uid: str) -> Exercise:
        """Retrieve an exercise by its application-level UID.

        Raises :class:`~app.repositories.NotFoundError` when no exercise
        matches ``uid``. Raises
        :class:`~app.repositories.ValidationError` when ``uid`` is not a
        non-empty string.
        """
        return self.repository.get_by_uid(uid)

    def list_exercises(self) -> list[Exercise]:
        """Retrieve all exercises."""
        return self.repository.get_all()

    def update_exercise(self, uid: str, data: dict[str, Any]) -> Exercise:
        """Update an existing exercise identified by ``uid`` with ``data``.

        Delegates to :meth:`ExerciseRepository.update`, which raises
        :class:`~app.repositories.NotFoundError` when the exercise is missing.
        """
        return self.repository.update(uid, data)

    def delete_exercise(self, uid: str) -> bool:
        """Delete the exercise identified by ``uid``.

        Returns ``True`` when the exercise was deleted. Raises
        :class:`~app.repositories.NotFoundError` when the exercise is missing.

        Note: deleting an exercise node also removes its
        ``CONTAINS_EXERCISE`` relationships at the database level; callers
        should use :meth:`WorkoutService.remove_exercise_from_workout` when
        they only want to disassociate an exercise from a workout.
        """
        return self.repository.delete(uid)

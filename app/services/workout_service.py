"""Service layer for ``Workout`` nodes.

Coordinates workout CRUD and the ``Workout -> Exercise``
``CONTAINS_EXERCISE`` relationship. Persistence is delegated to the
repositories; relationship rules live here.
"""

import logging
from typing import Any

from app.models.workout import Workout
from app.repositories import (
    ConflictError,
    ExerciseRepository,
    NotFoundError,
    WorkoutRepository,
)

logger = logging.getLogger(__name__)


class WorkoutService:
    """Service for ``Workout`` nodes.

    Coordinates workout CRUD and the ``Workout.exercises``
    :class:`~neomodel.RelationshipTo` relationship (direction
    ``Workout -> Exercise``, relation type ``CONTAINS_EXERCISE``).
    """

    def __init__(
        self,
        workout_repository: WorkoutRepository | None = None,
        exercise_repository: ExerciseRepository | None = None,
    ) -> None:
        self.workout_repository = workout_repository or WorkoutRepository()
        self.exercise_repository = exercise_repository or ExerciseRepository()

    def create_workout(self, data: dict[str, Any]) -> Workout:
        """Create and persist a new workout from ``data``.

        Delegates to :meth:`WorkoutRepository.create`, which validates the
        input and reports uniqueness violations as
        :class:`~app.repositories.ConflictError`.
        """
        return self.workout_repository.create(data)

    def get_workout_by_uid(self, uid: str) -> Workout:
        """Retrieve a workout by its application-level UID.

        Raises :class:`~app.repositories.NotFoundError` when no workout
        matches ``uid``. Raises
        :class:`~app.repositories.ValidationError` when ``uid`` is not a
        non-empty string.
        """
        return self.workout_repository.get_by_uid(uid)

    def list_workouts(self) -> list[Workout]:
        """Retrieve all workouts."""
        return self.workout_repository.get_all()

    def update_workout(self, uid: str, data: dict[str, Any]) -> Workout:
        """Update an existing workout identified by ``uid`` with ``data``.

        Delegates to :meth:`WorkoutRepository.update`, which raises
        :class:`~app.repositories.NotFoundError` when the workout is missing.
        """
        return self.workout_repository.update(uid, data)

    def delete_workout(self, uid: str) -> bool:
        """Delete the workout identified by ``uid``.

        Returns ``True`` when the workout was deleted. Raises
        :class:`~app.repositories.NotFoundError` when the workout is missing.

        Note: deleting a workout node removes its outgoing
        ``CONTAINS_EXERCISE`` relationships; the exercise nodes themselves are
        not deleted.
        """
        return self.workout_repository.delete(uid)

    def add_exercise_to_workout(
        self, workout_uid: str, exercise_uid: str
    ) -> Workout:
        """Add an existing exercise to an existing workout.

        Both the workout and the exercise are resolved through their
        repositories, which raise
        :class:`~app.repositories.NotFoundError` when a record is missing and
        :class:`~app.repositories.ValidationError` when a uid is invalid.

        The relationship direction is preserved as
        ``Workout -> Exercise`` (``CONTAINS_EXERCISE``). Neomodel's
        ``connect`` issues a ``MERGE``, so no duplicate relationship records
        are created. The service additionally guards with
        :meth:`RelationshipManager.is_connected` and raises
        :class:`~app.repositories.ConflictError` when the exercise is already
        associated with the workout.

        Returns the updated :class:`Workout`.
        """
        workout = self.workout_repository.get_by_uid(workout_uid)
        exercise = self.exercise_repository.get_by_uid(exercise_uid)

        if workout.exercises.is_connected(exercise):
            raise ConflictError(
                f"Exercise '{exercise.uid}' is already associated with "
                f"workout '{workout.uid}'."
            )

        workout.exercises.connect(exercise)
        return workout

    def remove_exercise_from_workout(
        self, workout_uid: str, exercise_uid: str
    ) -> Workout:
        """Remove an exercise from a workout without deleting the exercise node.

        Both the workout and the exercise are resolved through their
        repositories. Only the ``CONTAINS_EXERCISE`` relationship is removed;
        the exercise node itself is never deleted.

        Raises :class:`~app.repositories.NotFoundError` when the workout or
        exercise is missing, or when the exercise is not currently associated
        with the workout.

        Returns the updated :class:`Workout`.
        """
        workout = self.workout_repository.get_by_uid(workout_uid)
        exercise = self.exercise_repository.get_by_uid(exercise_uid)

        if not workout.exercises.is_connected(exercise):
            raise NotFoundError(
                f"Exercise '{exercise.uid}' is not associated with "
                f"workout '{workout.uid}'."
            )

        workout.exercises.disconnect(exercise)
        return workout

"""Integration tests for the Preacher Clan Fitness service layer.

These tests exercise ``UserService``, ``ExerciseService`` and
``WorkoutService`` against a real Neo4j database.

Test safety (see project requirements):
- The Neo4j target database is confirmed in ``setUpClass`` *before* any write.
- Tests only create records they also clean up, identified by a unique run id.
- Cleanup runs in ``tearDown`` even when a test fails.
- Only records and relationships created by the tests are removed. Pre-existing
  graph records are never touched and no broad deletion queries are used.
"""

import logging
import uuid
import unittest

from neomodel import db, get_config

from app.core.config import settings
from app.db.neomodel_config import configure_neomodel
from app.db.schema import install_schema

from app.models.exercise import Exercise
from app.models.user import User
from app.models.workout import Workout

from app.repositories import (
    ConflictError,
    NotFoundError,
    ValidationError,
    ExerciseRepository,
    UserRepository,
    WorkoutRepository,
)

from app.services import ExerciseService, UserService, WorkoutService

logger = logging.getLogger(__name__)


class BaseFitnessIntegrationTest(unittest.TestCase):
    """Base class: wires up Neo4j and tracks test-created records for cleanup."""

    run_id: str = ""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.run_id = uuid.uuid4().hex[:8]

        # Configure neomodel against the project's configured database.
        configure_neomodel()

        # Confirm reachability and the target database before performing any
        # writes. Neomodel binds every session to config.database_name, so that
        # is the database writes will actually go to.
        results, _ = db.cypher_query("RETURN 1 AS result")
        assert results[0][0] == 1, "Neo4j reachability check failed"
        cls.target_database = get_config().database_name
        assert cls.target_database == settings.NEO4J_DATABASE, (
            f"Target database '{cls.target_database}' does not match "
            f"configured database '{settings.NEO4J_DATABASE}'"
        )
        logger.info("Integration tests targeting database: %s", cls.target_database)

        # Ensure indexes/constraints exist (idempotent; safe on existing DB).
        install_schema()

    def setUp(self):
        super().setUp()
        # Instance-owned cleanup registry so tests never share cleanup state.
        self._cleanup: list = []

    def tearDown(self):
        # Delete in reverse creation order. ``DETACH DELETE`` removes a node's
        # relationships, so order is not critical; missing records (already
        # deleted by the test itself) are swallowed so cleanup always completes.
        errors = []
        for model, uid in reversed(self._cleanup):
            try:
                node = model.nodes.get(uid=uid)
                node.delete()
            except model.DoesNotExist:
                pass
            except Exception as exc:  # pragma: no cover - defensive
                errors.append(f"{model.__name__}({uid}): {exc}")
        self._cleanup.clear()
        if errors:
            raise AssertionError("Cleanup failed:\n" + "\n".join(errors))
        super().tearDown()

    def _track(self, node) -> None:
        """Register a node for deletion in tearDown."""
        self._cleanup.append((type(node), node.uid))

    def _unique_email(self, label: str = "user") -> str:
        return f"{label}_{self.run_id}_{uuid.uuid4().hex[:8]}@example.com"

    def _unique_name(self, label: str) -> str:
        return f"{label} {self.run_id} {uuid.uuid4().hex[:8]}"


class TestUserService(BaseFitnessIntegrationTest):
    def setUp(self):
        super().setUp()
        self.service = UserService()

    def test_create_user_success(self):
        data = {"name": self._unique_name("User"), "email": self._unique_email()}
        user = self.service.create_user(data)
        self.assertIsInstance(user, User)
        self.assertIsNotNone(user.uid)
        self.assertEqual(user.name, data["name"])
        self.assertEqual(user.email, data["email"])
        self._track(user)

    def test_get_user_by_uid(self):
        data = {"name": self._unique_name("User"), "email": self._unique_email()}
        created = self.service.create_user(data)
        self._track(created)
        fetched = self.service.get_user_by_uid(created.uid)
        self.assertEqual(fetched.uid, created.uid)
        self.assertEqual(fetched.email, data["email"])
        self.assertEqual(fetched.name, data["name"])

    def test_list_users_contains_created_user(self):
        data = {"name": self._unique_name("User"), "email": self._unique_email()}
        created = self.service.create_user(data)
        self._track(created)
        uids = {user.uid for user in self.service.list_users()}
        self.assertIn(created.uid, uids)

    def test_update_user(self):
        data = {"name": self._unique_name("User"), "email": self._unique_email()}
        created = self.service.create_user(data)
        self._track(created)
        updated = self.service.update_user(created.uid, {"name": "Updated Name"})
        self.assertEqual(updated.uid, created.uid)
        self.assertEqual(updated.name, "Updated Name")
        self.assertEqual(updated.email, data["email"])

    def test_delete_user(self):
        data = {"name": self._unique_name("User"), "email": self._unique_email()}
        created = self.service.create_user(data)
        self._track(created)
        result = self.service.delete_user(created.uid)
        self.assertTrue(result)
        with self.assertRaises(NotFoundError):
            self.service.get_user_by_uid(created.uid)

    def test_delete_missing_user_raises_not_found(self):
        with self.assertRaises(NotFoundError):
            self.service.delete_user("00000000-0000-0000-0000-000000000000")

    def test_get_missing_user_raises_not_found(self):
        with self.assertRaises(NotFoundError):
            self.service.get_user_by_uid("00000000-0000-0000-0000-000000000000")

    def test_update_missing_user_raises_not_found(self):
        with self.assertRaises(NotFoundError):
            self.service.update_user(
                "00000000-0000-0000-0000-000000000000", {"name": "X"}
            )

    def test_get_user_with_invalid_uid_raises_validation_error(self):
        for bad_uid in ["", "   ", None, 123]:
            with self.subTest(bad_uid=bad_uid):
                with self.assertRaises(ValidationError):
                    self.service.get_user_by_uid(bad_uid)

    def test_create_user_missing_required_field_raises_validation_error(self):
        with self.assertRaises(ValidationError):
            self.service.create_user({"email": self._unique_email()})

    def test_create_user_with_unknown_field_raises_validation_error(self):
        with self.assertRaises(ValidationError):
            self.service.create_user(
                {"name": "X", "email": self._unique_email(), "not_a_field": 1}
            )

    def test_create_duplicate_email_raises_conflict(self):
        data = {
            "name": self._unique_name("User"),
            "email": self._unique_email(),
        }
        created = self.service.create_user(data)
        self._track(created)
        with self.assertRaises(ConflictError):
            self.service.create_user(
                {"name": "Duplicate", "email": data["email"]}
            )


class TestExerciseService(BaseFitnessIntegrationTest):
    def setUp(self):
        super().setUp()
        self.service = ExerciseService()

    def _create_exercise(self, **overrides):
        data = {
            "name": self._unique_name("Exercise"),
            "description": "A test exercise.",
            "muscle_group": "legs",
            "equipment": "bodyweight",
            "difficulty": "beginner",
            "duration_seconds": 60,
        }
        data.update(overrides)
        exercise = self.service.create_exercise(data)
        self._track(exercise)
        return exercise

    def test_create_exercise_success(self):
        exercise = self._create_exercise()
        self.assertIsInstance(exercise, Exercise)
        self.assertIsNotNone(exercise.uid)
        self.assertEqual(exercise.muscle_group, "legs")
        self.assertEqual(exercise.duration_seconds, 60)

    def test_get_exercise_by_uid(self):
        created = self._create_exercise()
        fetched = self.service.get_exercise_by_uid(created.uid)
        self.assertEqual(fetched.uid, created.uid)
        self.assertEqual(fetched.name, created.name)

    def test_list_exercises_contains_created_exercise(self):
        created = self._create_exercise()
        uids = {ex.uid for ex in self.service.list_exercises()}
        self.assertIn(created.uid, uids)

    def test_update_exercise(self):
        created = self._create_exercise()
        updated = self.service.update_exercise(
            created.uid, {"difficulty": "advanced", "duration_seconds": 120}
        )
        self.assertEqual(updated.uid, created.uid)
        self.assertEqual(updated.difficulty, "advanced")
        self.assertEqual(updated.duration_seconds, 120)
        self.assertEqual(updated.name, created.name)

    def test_delete_exercise(self):
        created = self._create_exercise()
        result = self.service.delete_exercise(created.uid)
        self.assertTrue(result)
        with self.assertRaises(NotFoundError):
            self.service.get_exercise_by_uid(created.uid)

    def test_delete_missing_exercise_raises_not_found(self):
        with self.assertRaises(NotFoundError):
            self.service.delete_exercise("00000000-0000-0000-0000-000000000000")

    def test_get_missing_exercise_raises_not_found(self):
        with self.assertRaises(NotFoundError):
            self.service.get_exercise_by_uid("00000000-0000-0000-0000-000000000000")

    def test_update_missing_exercise_raises_not_found(self):
        with self.assertRaises(NotFoundError):
            self.service.update_exercise(
                "00000000-0000-0000-0000-000000000000", {"name": "X"}
            )

    def test_get_exercise_with_invalid_uid_raises_validation_error(self):
        with self.assertRaises(ValidationError):
            self.service.get_exercise_by_uid("")

    def test_create_exercise_missing_required_field_raises_validation_error(self):
        # ``name`` is required; omitting it entirely triggers validation.
        with self.assertRaises(ValidationError):
            self.service.create_exercise({"description": "A test exercise."})

    def test_create_exercise_with_unknown_field_raises_validation_error(self):
        with self.assertRaises(ValidationError):
            self.service.create_exercise(
                {"name": self._unique_name("Exercise"), "bogus": 1}
            )


class TestWorkoutService(BaseFitnessIntegrationTest):
    def setUp(self):
        super().setUp()
        self.workout_service = WorkoutService(
            workout_repository=WorkoutRepository(),
            exercise_repository=ExerciseRepository(),
        )
        self.exercise_service = ExerciseService()

    def _create_workout(self, **overrides):
        data = {"name": self._unique_name("Workout"), "description": "A test workout."}
        data.update(overrides)
        workout = self.workout_service.create_workout(data)
        self._track(workout)
        return workout

    def _create_exercise(self, **overrides):
        data = {
            "name": self._unique_name("Exercise"),
            "description": "A test exercise.",
            "muscle_group": "legs",
        }
        data.update(overrides)
        exercise = self.exercise_service.create_exercise(data)
        self._track(exercise)
        return exercise

    def test_create_workout_success(self):
        workout = self._create_workout()
        self.assertIsInstance(workout, Workout)
        self.assertIsNotNone(workout.uid)
        self.assertEqual(workout.description, "A test workout.")

    def test_get_workout_by_uid(self):
        created = self._create_workout()
        fetched = self.workout_service.get_workout_by_uid(created.uid)
        self.assertEqual(fetched.uid, created.uid)
        self.assertEqual(fetched.name, created.name)

    def test_list_workouts_contains_created_workout(self):
        created = self._create_workout()
        uids = {w.uid for w in self.workout_service.list_workouts()}
        self.assertIn(created.uid, uids)

    def test_update_workout(self):
        created = self._create_workout()
        updated = self.workout_service.update_workout(
            created.uid, {"description": "Updated description"}
        )
        self.assertEqual(updated.uid, created.uid)
        self.assertEqual(updated.description, "Updated description")
        self.assertEqual(updated.name, created.name)

    def test_delete_workout(self):
        created = self._create_workout()
        result = self.workout_service.delete_workout(created.uid)
        self.assertTrue(result)
        with self.assertRaises(NotFoundError):
            self.workout_service.get_workout_by_uid(created.uid)

    def test_delete_missing_workout_raises_not_found(self):
        with self.assertRaises(NotFoundError):
            self.workout_service.delete_workout("00000000-0000-0000-0000-000000000000")

    def test_get_missing_workout_raises_not_found(self):
        with self.assertRaises(NotFoundError):
            self.workout_service.get_workout_by_uid("00000000-0000-0000-0000-000000000000")

    def test_add_exercise_to_workout(self):
        workout = self._create_workout()
        exercise = self._create_exercise()
        result = self.workout_service.add_exercise_to_workout(workout.uid, exercise.uid)
        self.assertIsInstance(result, Workout)
        self.assertTrue(result.exercises.is_connected(exercise))
        self.assertEqual(result.uid, workout.uid)

    def test_add_exercise_to_workout_duplicate_raises_conflict(self):
        workout = self._create_workout()
        exercise = self._create_exercise()
        self.workout_service.add_exercise_to_workout(workout.uid, exercise.uid)
        with self.assertRaises(ConflictError):
            self.workout_service.add_exercise_to_workout(workout.uid, exercise.uid)

    def test_remove_exercise_from_workout(self):
        workout = self._create_workout()
        exercise = self._create_exercise()
        self.workout_service.add_exercise_to_workout(workout.uid, exercise.uid)
        self.assertTrue(workout.exercises.is_connected(exercise))
        result = self.workout_service.remove_exercise_from_workout(
            workout.uid, exercise.uid
        )
        self.assertIsInstance(result, Workout)
        self.assertFalse(workout.exercises.is_connected(exercise))

    def test_remove_exercise_not_associated_raises_not_found(self):
        workout = self._create_workout()
        exercise = self._create_exercise()
        with self.assertRaises(NotFoundError):
            self.workout_service.remove_exercise_from_workout(workout.uid, exercise.uid)

    def test_add_exercise_to_workout_missing_workout_raises_not_found(self):
        exercise = self._create_exercise()
        with self.assertRaises(NotFoundError):
            self.workout_service.add_exercise_to_workout(
                "00000000-0000-0000-0000-000000000000", exercise.uid
            )

    def test_add_exercise_to_workout_missing_exercise_raises_not_found(self):
        workout = self._create_workout()
        with self.assertRaises(NotFoundError):
            self.workout_service.add_exercise_to_workout(
                workout.uid, "00000000-0000-0000-0000-000000000000"
            )

    def test_remove_exercise_from_workout_missing_workout_raises_not_found(self):
        exercise = self._create_exercise()
        with self.assertRaises(NotFoundError):
            self.workout_service.remove_exercise_from_workout(
                "00000000-0000-0000-0000-000000000000", exercise.uid
            )

    def test_delete_workout_removes_relationship_but_not_exercise(self):
        workout = self._create_workout()
        exercise = self._create_exercise()
        self.workout_service.add_exercise_to_workout(workout.uid, exercise.uid)
        result = self.workout_service.delete_workout(workout.uid)
        self.assertTrue(result)
        # The workout is gone ...
        with self.assertRaises(NotFoundError):
            self.workout_service.get_workout_by_uid(workout.uid)
        # ... but the exercise node still exists (relationship removed via DETACH DELETE).
        fetched = self.exercise_service.get_exercise_by_uid(exercise.uid)
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched.uid, exercise.uid)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    unittest.main()

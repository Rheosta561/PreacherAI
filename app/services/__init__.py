"""Service package with lazy imports for the inactive graph CRUD layer."""

__all__ = ["ExerciseService", "UserService", "WorkoutService"]


def __getattr__(name: str):
    if name == "ExerciseService":
        from app.services.exercise_service import ExerciseService
        return ExerciseService
    if name == "UserService":
        from app.services.user_service import UserService
        return UserService
    if name == "WorkoutService":
        from app.services.workout_service import WorkoutService
        return WorkoutService
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

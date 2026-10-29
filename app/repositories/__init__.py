"""Repository layer for the Preacher Clan Fitness API.

Provides CRUD repositories for the ``User``, ``Exercise`` and ``Workout``
Neomodel node models, plus the exception types used to report repository
outcomes to callers without exposing internal database details or credentials.

All database access lives in the repositories. Concrete repositories subclass
:class:`BaseRepository` and set ``model`` to the node class they manage; the
shared ``create``/``get_by_uid``/``get_all``/``update``/``delete`` logic is
implemented once in the base class.
"""

from typing import Any, TypeVar, Generic

from neomodel import StructuredNode
from neomodel.exceptions import (
    ConstraintValidationFailed,
    RequiredProperty,
    UniqueProperty,
)

T = TypeVar("T", bound=StructuredNode)


class RepositoryError(Exception):
    """Base exception for all repository-layer failures."""


class NotFoundError(RepositoryError):
    """Requested record does not exist."""


class ConflictError(RepositoryError):
    """Operation would violate a uniqueness constraint (e.g. duplicate email/uid)."""


class ValidationError(RepositoryError):
    """Input data is invalid (unknown field, missing required field, bad uid)."""


class BaseRepository(Generic[T]):
    """Generic CRUD repository backed by a Neomodel ``StructuredNode``.

    Concrete repositories set ``model`` to the node class they manage.
    Neomodel 7.0.0 APIs are used exclusively; no raw Cypher is required for
    these operations.
    """

    model: type[T]

    def __init__(self, model: type[T] | None = None) -> None:
        if model is not None:
            self.model = model
        if not issubclass(self.model, StructuredNode):
            raise TypeError(
                f"{self.__class__.__name__}.model must be a StructuredNode subclass, "
                f"got {self.model!r}"
            )

    #  validation

    def _property_names(self) -> set[str]:
        return set(
            self.model.defined_properties(aliases=False, rels=False).keys()
        )

    def _validate_uid(self, uid: Any) -> str:
        if not isinstance(uid, str) or not uid.strip():
            raise ValidationError("uid must be a non-empty string.")
        return uid.strip()

    def _validate_fields(self, data: dict[str, Any], *, partial: bool = False) -> None:
        valid = self._property_names()
        for key in data:
            if key not in valid:
                raise ValidationError(
                    f"Unknown field '{key}' for {self.model.__name__}. "
                    f"Valid fields: {sorted(valid)}."
                )
        if not partial:
            for name in self.model.__required_properties__:
                if name == "uid":
                    # UniqueIdProperty auto-generates a uid on create.
                    continue
                if data.get(name) is None:
                    raise ValidationError(
                        f"Required field '{name}' is missing for {self.model.__name__}."
                    )

    @staticmethod
    def _conflict_message(model_name: str) -> str:
        return (
            f"A uniqueness constraint on {model_name} was violated "
            f"(for example, a duplicate email or uid)."
        )

    # CRUD

    def create(self, data: dict[str, Any]) -> T:
        """Create and persist a new node from ``data``."""
        if not isinstance(data, dict):
            raise ValidationError("data must be a mapping of properties.")
        self._validate_fields(data, partial=False)
        node = self.model(**data)
        try:
            node.save()
        except RequiredProperty as exc:  # safety net; pre-validated above
            raise ValidationError(
                f"Required property '{exc.property_name}' is missing for "
                f"{self.model.__name__}."
            ) from exc
        except (UniqueProperty, ConstraintValidationFailed):
            # Neomodel translates Neo4j unique-constraint violations to
            # UniqueProperty/ConstraintValidationFailed. Report a generic
            # conflict instead of leaking the driver error to callers.
            raise ConflictError(self._conflict_message(self.model.__name__)) from None
        return node

    def get_by_uid(self, uid: str) -> T:
        """Retrieve a single node by its application-level UID."""
        uid = self._validate_uid(uid)
        try:
            return self.model.nodes.get(uid=uid)
        except self.model.DoesNotExist:
            raise NotFoundError(
                f"{self.model.__name__} with uid '{uid}' not found."
            ) from None

    def get_all(self) -> list[T]:
        """Retrieve all nodes of this model."""
        return list(self.model.nodes.all())

    def update(self, uid: str, data: dict[str, Any]) -> T:
        """Update an existing node identified by ``uid`` with ``data``."""
        if not isinstance(data, dict):
            raise ValidationError("data must be a mapping of properties.")
        self._validate_fields(data, partial=True)
        node = self.get_by_uid(uid)  # raises NotFoundError if missing
        for key, value in data.items():
            setattr(node, key, value)
        try:
            node.save()
        except RequiredProperty as exc:
            raise ValidationError(
                f"Required property '{exc.property_name}' is missing for "
                f"{self.model.__name__}."
            ) from exc
        except (UniqueProperty, ConstraintValidationFailed):
            raise ConflictError(self._conflict_message(self.model.__name__)) from None
        return node

    def delete(self, uid: str) -> bool:
        """Delete the node identified by ``uid``. Returns ``True`` when deleted."""
        node = self.get_by_uid(uid)  # raises NotFoundError if missing
        node.delete()
        return True


from app.repositories.exercise_repository import ExerciseRepository  
from app.repositories.user_repository import UserRepository  
from app.repositories.workout_repository import WorkoutRepository  

__all__ = [
    "RepositoryError",
    "NotFoundError",
    "ConflictError",
    "ValidationError",
    "BaseRepository",
    "ExerciseRepository",
    "UserRepository",
    "WorkoutRepository",
]

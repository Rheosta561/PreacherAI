"""Langfuse tracing for the Preacher Clan fitness chat service."""
from __future__ import annotations

import logging
from typing import Any

from app.core.config import settings

logger = logging.getLogger(__name__)

_langfuse_initialized = False


def init_langfuse() -> None:
    """Initialize the Langfuse client singleton.

    Must be called after environment variables are loaded (e.g. inside the
    FastAPI lifespan). Safe to call multiple times.
    """
    global _langfuse_initialized
    if _langfuse_initialized:
        return
    if not settings.LANGFUSE_PUBLIC_KEY or not settings.LANGFUSE_SECRET_KEY:
        logger.info(
            "Langfuse credentials not configured; tracing disabled. "
            "Set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY to enable."
        )
        return
    from langfuse import Langfuse

    Langfuse(
        public_key=settings.LANGFUSE_PUBLIC_KEY,
        secret_key=settings.LANGFUSE_SECRET_KEY,
        host=settings.LANGFUSE_HOST,
    )
    _langfuse_initialized = True
    logger.info(
        "Langfuse tracing initialized host=%s environment=%s",
        settings.LANGFUSE_HOST,
        settings.LANGFUSE_ENVIRONMENT,
    )


def start_chat_observation(
    *, user_id: str, session_id: str, message: str
) -> Any | None:
    """Start a request span without LangChain's sync callback/context bridge.

    Langfuse's sync LangChain callback can detach an OpenTelemetry context token
    from a worker thread different from the one that created it. A manually
    managed span avoids that cross-context callback path for async SSE streams.
    """
    if not _langfuse_initialized:
        return None
    from langfuse import get_client, propagate_attributes

    metadata = {
        "app": settings.APP_NAME,
        "env": settings.APP_ENV,
        "user_id": user_id,
        "session_id": session_id,
    }
    # Enter and exit synchronously around span creation; no async callback
    # resumes later in a copied context.
    try:
        with propagate_attributes(
            user_id=user_id,
            session_id=session_id,
            tags=["fitness-chat"],
            environment=settings.LANGFUSE_ENVIRONMENT,
        ):
            return get_client().start_observation(
                name="chat-response",
                as_type="agent",
                input=message,
                metadata=metadata,
            )
    except Exception:
        logger.exception("Could not start Langfuse chat span; continuing without tracing")
        return None


def flush_langfuse() -> None:
    """Flush any queued Langfuse events before the process exits."""
    if not _langfuse_initialized:
        return
    from langfuse import get_client

    try:
        get_client().flush()
    except Exception:  # pragma: no cover - best-effort flush at shutdown
        logger.exception("Failed to flush Langfuse events")


def shutdown_langfuse() -> None:
    """Shut down the Langfuse client singleton."""
    global _langfuse_initialized
    flush_langfuse()
    _langfuse_initialized = False

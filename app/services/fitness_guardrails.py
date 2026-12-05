"""Fail-closed, low-overhead fitness scope checks for Lagertha."""
from __future__ import annotations

import asyncio
import logging
import os
import time
from pathlib import Path
from typing import Literal

from app.core.config import settings

logger = logging.getLogger(__name__)
RailRole = Literal["user", "assistant"]

BLOCKED_INPUT_MESSAGE = "I can help with fitness, training, and Preacher Clan workout features."
BLOCKED_OUTPUT_MESSAGE = "I can't provide that response, but I can help with fitness or training."

_rails = None
_rails_lock = asyncio.Lock()


async def _get_rails():
    global _rails
    if _rails is not None:
        return _rails

    async with _rails_lock:
        if _rails is not None:
            return _rails
        if not settings.NVIDIA_API_KEY:
            raise RuntimeError("NVIDIA_API_KEY is required for fitness scope guardrails")

        os.environ["NVIDIA_API_KEY"] = settings.NVIDIA_API_KEY
        from nemoguardrails import LLMRails, RailsConfig

        config_path = Path(settings.NEMO_GUARDRAILS_CONFIG)
        if not config_path.is_absolute():
            config_path = Path(__file__).resolve().parents[2] / config_path
        _rails = LLMRails(RailsConfig.from_path(str(config_path)))
        return _rails


async def is_in_scope(text: str, role: RailRole, *, user_message: str | None = None) -> bool:
    """Return true only when the configured scope rail explicitly passes.

    The same hosted classifier checks one input before agent execution and the
    completed answer once after generation. A timeout or classifier error fails
    closed, so a provider outage cannot disable policy enforcement.
    """
    from nemoguardrails.rails.llm.options import RailStatus, RailType

    started = time.perf_counter()
    role_type = RailType.INPUT if role == "user" else RailType.OUTPUT
    messages = []
    if role == "assistant" and user_message is not None:
        messages.append({"role": "user", "content": user_message})
    messages.append({"role": role, "content": text})

    try:
        rails = await _get_rails()
        result = await asyncio.wait_for(
            rails.check_async(messages, rail_types=[role_type]),
            timeout=settings.GUARDRAILS_TIMEOUT_SECONDS,
        )
        allowed = result.status == RailStatus.PASSED
        logger.info(
            "Lagertha guardrail role=%s result=%s duration_ms=%d",
            role,
            "passed" if allowed else "blocked",
            round((time.perf_counter() - started) * 1000),
        )
        return allowed
    except Exception as error:
        logger.warning(
            "Lagertha guardrail role=%s result=unavailable error=%s duration_ms=%d",
            role,
            type(error).__name__,
            round((time.perf_counter() - started) * 1000),
        )
        return False

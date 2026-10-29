import logging
import os
from collections.abc import AsyncIterator

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from app.llm.groq_client import groq_llm

logger = logging.getLogger(__name__)

load_dotenv()
SYSTEM_PROMPT = """
You are the fitness intelligence assistant for Preacher Clan,
a fitness and workout-planning application.

Your responsibilities:
- Explain fitness concepts clearly.
- Provide practical workout and training guidance.
- Help users understand exercise techniques and programming.
- Be honest when you lack sufficient information.
- Avoid inventing personal workout data or claiming to have
  accessed user information when no such access exists.

Keep responses clear, useful, and appropriately concise.
"""

llm = groq_llm


async def stream_chat_response(message: str) -> AsyncIterator[str]:
    messages = [
        SystemMessage(
            content=(
                SYSTEM_PROMPT.strip() + "\n\n"
            )
        ),
        HumanMessage(content=message),
    ]

    try:
        async for chunk in llm.astream(messages):
            if isinstance(chunk.content, str) and chunk.content:
                yield chunk.content
    except Exception:
        logger.exception("Failed to stream chat response from LLM.")
        raise
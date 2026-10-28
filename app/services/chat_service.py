import logging
import os
from collections.abc import AsyncIterator

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

logger = logging.getLogger(__name__)

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "llama-3.3-70b-versatile",
)

if not GROQ_API_KEY:
    raise RuntimeError("GROQ_API_KEY is missing from the .env file")


llm = ChatGroq(
    model=GROQ_MODEL,
    api_key=GROQ_API_KEY,
    temperature=0.7,
    streaming=True,
)


async def stream_chat_response(message: str) -> AsyncIterator[str]:
    messages = [
        SystemMessage(
            content=(
                "You are a helpful assistant for Preacher Clan, "
                "a fitness and workout-planning application. "
                "Give clear, accurate, and practical answers."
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
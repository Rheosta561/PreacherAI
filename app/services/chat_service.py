import logging
from collections.abc import AsyncIterator

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
)

from app.llm.groq_client import groq_llm
from app.services.conversation_service import (
    get_conversation_history,
    save_conversation,
)

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a helpful assistant for Preacher Clan, "
    "a fitness and workout-planning application. "
    "Give clear, accurate, and practical answers. Use connected Preacher Clan "
    "MCP tools for authenticated profile and workout split data. Ask before "
    "making any write, and never claim a change unless the tool confirms it. "
    "Do not provide medical diagnosis; encourage professional care for injury concerns."
)

MAX_HISTORY_MESSAGES = 20


async def stream_chat_response(
    conversation_id: str,
    message: str,
) -> AsyncIterator[str]:

    history = get_conversation_history(conversation_id)

    # Keep only the most recent messages to limit context growth.
    history = history[-MAX_HISTORY_MESSAGES:]

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        *history,
        HumanMessage(content=message),
    ]

    response_parts: list[str] = []

    try:
        async for chunk in groq_llm.astream(messages):
            if isinstance(chunk.content, str) and chunk.content:
                response_parts.append(chunk.content)
                yield chunk.content

        # Save the exchange only after generation completes.
        assistant_response = "".join(response_parts)

        updated_history = [
            *get_conversation_history(conversation_id),
            HumanMessage(content=message),
            AIMessage(content=assistant_response),
        ]

        save_conversation(conversation_id, updated_history)

    except Exception:
        logger.exception(
            "Failed to generate response. Conversation ID: %s",
            conversation_id,
        )
        raise

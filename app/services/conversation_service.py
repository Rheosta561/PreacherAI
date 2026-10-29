import logging

from langchain_core.messages import BaseMessage

logger = logging.getLogger(__name__)

# Temporary storage. Conversations disappear when the server restarts.
_conversations: dict[str, list[BaseMessage]] = {}


def get_conversation_history(
    conversation_id: str,
) -> list[BaseMessage]:
    return _conversations.get(conversation_id, []).copy()


def save_conversation(
    conversation_id: str,
    messages: list[BaseMessage],
) -> None:
    _conversations[conversation_id] = messages

    logger.info(
        "Conversation history updated. Conversation ID: %s",
        conversation_id,
    )


def clear_conversation(conversation_id: str) -> bool:
    if conversation_id not in _conversations:
        return False

    del _conversations[conversation_id]

    logger.info(
        "Conversation history cleared. Conversation ID: %s",
        conversation_id,
    )

    return True
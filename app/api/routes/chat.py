import json
import logging
from uuid import uuid4

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from app.schemas.chat import ChatRequest
from app.services.chat_service import stream_chat_response
from app.services.conversation_service import clear_conversation

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/chat", tags=["Chat"])


@router.post("")
async def chat(request: ChatRequest):
    conversation_id = request.conversation_id or str(uuid4())

    async def event_stream():
        # Tell the client which conversation ID to reuse.
        yield (
            f"data: {json.dumps({
                'type': 'conversation',
                'conversation_id': conversation_id,
            })}\n\n"
        )

        try:
            async for token in stream_chat_response(
                conversation_id=conversation_id,
                message=request.message,
            ):
                payload = json.dumps({
                    "type": "token",
                    "content": token,
                })

                yield f"data: {payload}\n\n"

            yield 'data: {"type": "done"}\n\n'

        except Exception:
            logger.exception(
                "Chat request failed. Conversation ID: %s",
                conversation_id,
            )

            error_payload = json.dumps({
                "type": "error",
                "message": "Failed to generate a response.",
            })

            yield f"data: {error_payload}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.delete("/{conversation_id}")
async def delete_conversation(conversation_id: str):
    deleted = clear_conversation(conversation_id)

    if not deleted:
        return {
            "success": False,
            "message": "Conversation not found.",
        }

    return {
        "success": True,
        "message": "Conversation history cleared.",
    }
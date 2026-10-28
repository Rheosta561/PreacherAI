import json
import logging

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

logger = logging.getLogger(__name__)

from app.schemas.chat import ChatRequest
from app.services.chat_service import stream_chat_response

router = APIRouter(prefix="/api/v1/chat", tags=["Chat"])


@router.post("")
async def chat(request: ChatRequest):
    async def event_stream():
        try:
            async for token in stream_chat_response(request.message):
                payload = json.dumps(
                    {
                        "type": "token",
                        "content": token,
                    }
                )
                yield f"data: {payload}\n\n"

            yield 'data: {"type": "done"}\n\n'

        except Exception:
            logger.exception("Error while streaming chat response.")
            error_payload = json.dumps(
                {
                    "type": "error",
                    "message": "Failed to generate a response.",
                }
            )
            yield f"data: {error_payload}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
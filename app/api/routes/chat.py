import json
import logging
from uuid import uuid4

import httpx

from fastapi import APIRouter, Depends, Header, HTTPException
from fastapi.responses import StreamingResponse

from app.middleware.authMiddleware import verify_chat_auth
from app.schemas.chat import ChatRequest
from app.services.chat_service import (
    authenticate_chat_request,
    clear_agent_conversation,
    stream_chat_response,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/chat", tags=["Chat"])


@router.post(
    "",
    dependencies=[Depends(verify_chat_auth)],
)
async def chat(
    request: ChatRequest,
    authorization: str | None = Header(default=None),
    mcp_authorization: str | None = Header(default=None, alias="X-PreacherClan-MCP-Token"),
):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="A Preacher Clan login access token is required.")
    login_access_token = authorization.removeprefix("Bearer ").strip()
    mcp_token = mcp_authorization.removeprefix("Bearer ").strip() if mcp_authorization and mcp_authorization.startswith("Bearer ") else mcp_authorization
    try:
        authenticated_mcp_token, subject = await authenticate_chat_request(login_access_token, mcp_token)
    except ValueError as exc:
        raise HTTPException(status_code=401 if not mcp_token else 403, detail=str(exc)) from exc
    except httpx.HTTPError as exc:
        logger.exception("Preacher Clan backend token validation failed")
        raise HTTPException(status_code=502, detail="Could not validate credentials with Preacher Clan.") from exc
    conversation_id = request.conversation_id or str(uuid4())

    async def event_stream():
        yield f"event: conversation\ndata: {json.dumps({'type': 'conversation', 'conversation_id': conversation_id, 'schema_version': 1})}\n\n"
        try:
            async for item in stream_chat_response(
                conversation_id,
                request.message,
                authenticated_mcp_token,
                subject,
                request.approval_decision,
            ):
                yield f"event: {item['type']}\ndata: {json.dumps(item, default=str)}\n\n"
        except Exception:
            logger.exception("Fitness agent request failed. Conversation ID: %s", conversation_id)
            yield 'event: error\ndata: {"type":"error","message":"Failed to generate a response."}\n\n'

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.delete(
    "/{conversation_id}",
    dependencies=[Depends(verify_chat_auth)],
)
async def delete_conversation(
    conversation_id: str,
    authorization: str | None = Header(default=None),
):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="A Preacher Clan login access token is required.")
    try:
        await clear_agent_conversation(conversation_id, authorization.removeprefix("Bearer ").strip())
    except ValueError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail="Could not validate credentials with Preacher Clan.") from exc
    return {
        "success": True,
        "message": "Conversation history cleared.",
    }

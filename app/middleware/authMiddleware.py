"""Authentication middleware for the chat API.

Protects the chat endpoints by requiring an ``x-chatAuth-header`` request
header whose value must match the ``CHAT_AUTH_SECRET`` environment variable.
Requests that do not provide a matching header are rejected with 401.
"""

from fastapi import Request, HTTPException, status, Depends

from app.core.config import settings

CHAT_AUTH_HEADER = "x-chatAuth-header"


async def verify_chat_auth(request: Request):
    """FastAPI dependency that guards the chat API with a shared secret header.

    Usage::

        @router.post("", dependencies=[Depends(verify_chat_auth)])
        async def chat(...): ...

    Raises:
        HTTPException: 401 when the header is missing or does not match the secret.
    """
    provided = request.headers.get(CHAT_AUTH_HEADER)
    if not provided or provided != settings.CHAT_AUTH_SECRET:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing chat authentication header",
        )
    return True

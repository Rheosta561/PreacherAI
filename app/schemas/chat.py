from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=10000)
    conversation_id: str | None = None
    approval_decision: str | None = Field(default=None, pattern="^(approve|reject)$")

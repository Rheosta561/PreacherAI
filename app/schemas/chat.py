from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="The message sent to the chatbot",
    )

    conversation_id: str | None = Field(
        default=None,
        description="ID of an existing conversation",
    )
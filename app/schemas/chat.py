from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="The message sent to the chatbot",
    )


class ChatResponse(BaseModel):
    message: str
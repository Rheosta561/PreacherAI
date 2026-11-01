from pydantic import AnyHttpUrl, BaseModel


class RagWebIndexRequest(BaseModel):
    url: AnyHttpUrl


class RagIndexResponse(BaseModel):
    success: bool
    source: str | None = None
    chunks_indexed: int = 0
    already_indexed: bool = False


"""FastAPI app for streaming fitness agent chat with document RAG.

The vector index is NOT built at startup. It must be populated through the
ingestion REST API (`POST /api/v1/ingest`, `POST /api/v1/ingest/batch`,
`POST /api/v1/ingest/upload`) before chat requests can retrieve passages.
This keeps asset files (PDFs) out of the Docker image and avoids crashing
the container on startup if NVIDIA or Chroma are unreachable.
"""
import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes.chat import router as chat_router
from app.api.routes.ingestion import router as ingestion_router
from app.api.routes.rag_index import router as rag_index_router
from app.services.rag_service import is_index_ready

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


app = FastAPI(
    title="Preacher Clan Fitness Chat",
    description="Streaming fitness agent with PDF RAG, MCP tools, fitness web search, and guardrails.",
    version="2.1.0",
    lifespan=lifespan,
)


@app.get("/health", tags=["Health Check"])
async def health_check():
    return {
        "status": "healthy",
        "service": "Preacher Clan Fitness Chat",
        "rag_index_ready": is_index_ready(),
        "inference": "hosted Groq; hosted NVIDIA guardrails and embeddings",
        "web_search": "fitness source allowlist",
    }


app.include_router(chat_router)
app.include_router(ingestion_router)
app.include_router(rag_index_router)

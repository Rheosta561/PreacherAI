"""FastAPI app for streaming fitness agent chat with document RAG.

The vector index is NOT built at startup. It must be populated through the
Pinecone RAG APIs (`POST /api/v1/rag/index/pdf` or `/web`) before chat
requests can retrieve passages. The separate `/api/v1/ingest/*` routes are
the legacy Neo4j graph ingestion API.
This keeps asset files (PDFs) out of the Docker image and avoids crashing
the container on startup if NVIDIA or Pinecone are unreachable.
"""
import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes.chat import router as chat_router
from app.api.routes.ingestion import router as ingestion_router
from app.api.routes.rag_index import router as rag_index_router
from app.core.config import settings
from app.core.langfuse import init_langfuse, shutdown_langfuse
from app.services.rag_service import get_index_status

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logging.getLogger().setLevel(logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_langfuse()
    logger.info(
        "Starting Preacher Clan Fitness Chat with hosted Pinecone RAG index=%s namespace=%s",
        settings.PINECONE_INDEX_NAME,
        settings.PINECONE_NAMESPACE,
    )
    yield
    shutdown_langfuse()
    logger.info("Shutting down Preacher Clan Fitness Chat")


app = FastAPI(
    title="Preacher Clan Fitness Chat",
    description="Streaming fitness agent with PDF RAG, MCP tools, fitness web search, and guardrails.",
    version="2.2.0",
    lifespan=lifespan,
)


@app.get("/health", tags=["Health Check"])
async def health_check():
    rag_status = await asyncio.to_thread(get_index_status)
    return {
        "status": "healthy",
        "service": "Preacher Clan Fitness Chat",
        "rag_index_ready": rag_status["ready"],
        "rag_index": rag_status,
        "inference": "hosted Groq; hosted NVIDIA guardrails; RAG embeddings follow Pinecone index schema",
        "web_search": "fitness source allowlist",
    }


app.include_router(chat_router)
app.include_router(ingestion_router)
app.include_router(rag_index_router)

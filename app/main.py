from fastapi import FastAPI
from app.api.routes.chat import router as chat_router
from app.api.routes.ingestion import router as ingestion_router
from contextlib import asynccontextmanager

from app.db.neomodel_config import configure_neomodel
from app.db.schema import install_schema
from neomodel import db
import logging 
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Initializing application.")

    try:
        configure_neomodel()
        logger.info("Neomodel configured successfully.")
        results, meta = db.cypher_query("RETURN 1 AS result")
        logger.info("Neo4j connection verified: %s", results[0][0])
        install_schema()
        logger.info("Schema installation complete.")

        yield

    finally:
        db.close_connection()
        logger.info("Neomodel connection closed.")


app = FastAPI(
    title ="Preacher clan fitness API",
    description="This is a simple API for the Preacher clan fitness app",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health" , tags=["Health Check"])
async def health_check():
    """
    Health check endpoint to verify that the API is running.
    """
    return {
        "status": "healthy",
        "message": "The API is running smoothly.",
        "service": "Preacher clan fitness API"
    }

app.include_router(chat_router)
app.include_router(ingestion_router)
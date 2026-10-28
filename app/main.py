from fastapi import FastAPI
from app.api.routes.chat import router as chat_router
app = FastAPI(
    title ="Preacher clan fitness API",
    description="This is a simple API for the Preacher clan fitness app",
    version="1.0.0"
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
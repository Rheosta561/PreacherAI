from langchain_groq import ChatGroq

from app.core.config import settings
import logging 

logger = logging.getLogger(__name__)

try:
    groq_llm = ChatGroq(
        model=settings.GROQ_MODEL,
        api_key=settings.GROQ_API_KEY,
        temperature=0.7,
        streaming=True,
    )
except Exception as e:
    logger.exception("Failed to initialize Groq LLM client.")
    raise RuntimeError("Failed to initialize Groq LLM client.") from e
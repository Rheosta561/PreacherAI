from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    APP_NAME: str = "Preacher Clan Fitness Intelligence"
    APP_ENV: str = "development"
    APP_HOST: str = "127.0.0.1"
    APP_PORT: int = 8000

    PREACHERCLAN_BACKEND_URL: str = "http://localhost:3000"
    PREACHERCLAN_MCP_URL: str = "http://localhost:3000/mcp"
    GROQ_API_KEY: str
    GROQ_MODEL: str = "llama-3.3-70b-versatile"
    # Groq's llama-3.3-70b-versatile context limit. Keep aligned with .env.example
    # so ordinary conversations don't trigger an unnecessary summary completion.
    GROQ_CONTEXT_WINDOW_TOKENS: int = 131072
    CONTEXT_COMPACTION_THRESHOLD: float = 0.8
    CONTEXT_KEEP_RECENT_TURNS: int = 4
    CONTEXT_SUMMARY_MAX_TOKENS: int = 1200
    NEMO_GUARDRAILS_CONFIG: str = "config/guardrails"
    GUARDRAILS_TIMEOUT_SECONDS: float = 4.0
    NVIDIA_API_KEY: str | None = None
    NVIDIA_EMBEDDING_BASE_URL: str = "https://integrate.api.nvidia.com/v1"
    NVIDIA_EMBEDDING_MODEL: str = "nvidia/nemotron-3.5-embed-1b"
    NVIDIA_EMBEDDING_DIMENSIONS: int = 2048
    NVIDIA_EMBEDDING_BATCH_SIZE: int = 16
    RAG_PDF_PATH: str = "Physical_Activity_Guidelines_2nd_edition.pdf"
    PINECONE_API_KEY: str | None = None
    PINECONE_INDEX_NAME: str = "preacherclan-fitness"
    PINECONE_NAMESPACE: str = "fitness-knowledge"
    RAG_CHUNK_SIZE: int = 900
    RAG_CHUNK_OVERLAP: int = 120
    RAG_INDEX_CHUNK_BATCH_SIZE: int = 32
    RAG_TOP_K: int = 4

    # Shared secret used to protect the chat API via the x-chatAuth-header header.
    CHAT_AUTH_SECRET: str

    # Concurrency cap for parallel chunk LLM extraction during ingestion.
    INGESTION_MAX_CONCURRENCY: int = 4

    # Langfuse AI observability / tracing configuration.
    LANGFUSE_PUBLIC_KEY: str | None = None
    LANGFUSE_SECRET_KEY: str | None = None
    LANGFUSE_HOST: str = "https://us.cloud.langfuse.com"
    LANGFUSE_ENVIRONMENT: str = "development"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )


settings = Settings()

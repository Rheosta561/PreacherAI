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
    GROQ_CONTEXT_WINDOW_TOKENS: int = 131072
    CONTEXT_COMPACTION_THRESHOLD: float = 0.8
    CONTEXT_KEEP_RECENT_TURNS: int = 4
    CONTEXT_SUMMARY_MAX_TOKENS: int = 1200
    NEMO_GUARDRAILS_CONFIG: str = "config/guardrails"
    NVIDIA_API_KEY: str | None = None
    NVIDIA_EMBEDDING_BASE_URL: str = "https://integrate.api.nvidia.com/v1"
    NVIDIA_EMBEDDING_MODEL: str = "nvidia/nemotron-3.5-embed-1b"
    NVIDIA_EMBEDDING_DIMENSIONS: int = 2048
    NVIDIA_EMBEDDING_BATCH_SIZE: int = 16
    RAG_PDF_PATH: str = "Physical_Activity_Guidelines_2nd_edition.pdf"
    CHROMA_PERSIST_DIRECTORY: str = ".chroma"
    RAG_CHUNK_SIZE: int = 900
    RAG_CHUNK_OVERLAP: int = 120
    RAG_INDEX_CHUNK_BATCH_SIZE: int = 32
    RAG_TOP_K: int = 4

    # Shared secret used to protect the chat API via the x-chatAuth-header header.
    CHAT_AUTH_SECRET: str

    # Concurrency cap for parallel chunk LLM extraction during ingestion.
    INGESTION_MAX_CONCURRENCY: int = 4

    # Chroma configuration.
    CHROMA_PERSIST_DIRECTORY: str = ".chroma"
    # Chroma Cloud (hosted) settings. When CHROMA_USE_CLOUD is True and
    # CHROMA_CLOUD_API_KEY is set, the vector store connects to Chroma Cloud
    # instead of persisting locally.
    CHROMA_USE_CLOUD: bool = False
    CHROMA_CLOUD_API_KEY: str | None = None
    CHROMA_CLOUD_TENANT: str | None = None
    CHROMA_CLOUD_DATABASE: str | None = None

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )


settings = Settings()

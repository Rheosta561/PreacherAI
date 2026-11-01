from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    APP_NAME: str = "Preacher Clan Fitness Intelligence"
    APP_ENV: str = "development"
    APP_HOST: str = "127.0.0.1"
    APP_PORT: int = 8000

    GROQ_API_KEY: str
    GROQ_MODEL: str 
    NEO4J_URI: str = "bolt://localhost:7687"
    NEO4J_USERNAME: str = "neo4j"
    NEO4J_PASSWORD: str
    NEO4J_DATABASE: str = "neo4j"

    # Point to the Node backend MCP Streamable HTTP endpoint. The per-user
    # OAuth access token is supplied by the caller, never stored in settings.
    PREACHERCLAN_MCP_URL: str | None = None
    INGESTION_MAX_CONCURRENCY: int = 4
    NEMO_GUARDRAILS_CONFIG: str = "config/guardrails"
    NVIDIA_NIM_BASE_URL: str = "http://localhost:8000/v1"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )


settings = Settings()

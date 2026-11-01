# syntax=docker/dockerfile:1
FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

# Install uv for dependency management
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Compiler and headers are only used if a dependency needs a native build.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libssl-dev \
    libffi-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency files first for better layer caching
COPY pyproject.toml uv.lock requirements.txt ./

# Install Python dependencies
RUN uv sync --frozen --no-cache --no-dev --no-editable

# Copy the application source
COPY app ./app
COPY config ./config

# No PDF assets or Chroma index are baked into the image. The vector index is
# populated exclusively through the ingestion REST API:
#   POST /api/v1/rag/index/pdf  (multipart PDF upload)
#   POST /api/v1/rag/index/web  (public web article URL)
# See README.md for examples.

FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000 \
    APP_HOST=0.0.0.0

WORKDIR /app

# Install runtime system dependencies only. Compiler and headers stay in builder.
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create a non-root user
RUN groupadd -r appuser && useradd -r -g appuser -d /app -s /sbin/nologin appuser

# Copy the virtual environment from the builder stage
COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/app ./app
COPY --from=builder /app/config ./config

# Make the venv first on PATH
ENV PATH="/app/.venv/bin:$PATH"

# Chroma local persistence directory (used when CHROMA_USE_CLOUD=false)
VOLUME ["/app/.chroma"]

EXPOSE 8000

USER appuser

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

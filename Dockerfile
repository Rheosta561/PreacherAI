# syntax=docker/dockerfile:1
FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

# Pin uv so image builds use the same resolver/tool version consistently.
COPY --from=ghcr.io/astral-sh/uv:0.12.13 /uv /uvx /bin/

# Compiler and headers are only used if a dependency needs a native build.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libssl-dev \
    libffi-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

# pyproject.toml and uv.lock are authoritative for reproducible installs.
COPY pyproject.toml uv.lock ./

# Install Python dependencies
RUN uv sync --frozen --no-cache --no-dev --no-editable

# Copy the application source
COPY app ./app
COPY config ./config

# No PDF assets or Pinecone index are baked into the image. The vector index is
# populated exclusively through the ingestion REST API:
#   POST /api/v1/rag/index/pdf  (multipart PDF upload)
#   POST /api/v1/rag/index/configured-pdfs  (PDF(s) mounted into the container)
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

EXPOSE 8000

USER appuser

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD-SHELL curl --fail --silent --show-error "http://127.0.0.1:${PORT:-8000}/health" >/dev/null || exit 1

CMD ["sh", "-c", "exec uvicorn app.main:app --host ${APP_HOST:-0.0.0.0} --port ${PORT:-8000}"]

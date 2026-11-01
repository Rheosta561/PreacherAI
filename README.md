# Preacher Clan Fitness Intelligence — Backend

FastAPI backend for the Preacher Clan Fitness Intelligence application. Provides
user, exercise, and workout management backed by Neo4j (via Neomodel 7.0.0),
plus a knowledge ingestion pipeline that extracts structured fitness knowledge
from PDF documents and web articles and persists it into Neo4j with source
provenance.

## Current scope

- **User / Exercise / Workout CRUD** — existing service and repository layer
  backed by Neomodel `StructuredNode` models.
- **Knowledge ingestion pipeline** — new. Loads PDF documents and public web
  articles, extracts fitness entities and relationships using a Groq LLM
  (LangChain structured output), validates against an approved ontology, and
  persists the graph into Neo4j idempotently.
- **GraphRAG / retrieval / chatbot / workout generation / vector search** —
  not implemented. This is a knowledge-ingestion-only milestone.

## Technology stack

| Component | Version / source |
|---|---|
| FastAPI | >=0.162.0 |
| Neomodel | 7.0.0 |
| neo4j driver | 6.1.0 |
| LangChain Core | >=1.7.1 |
| LangChain Groq | >=1.1.3 |
| LangChain | >=1.2.0 |
| LangChain MCP Adapters | >=0.2.0 |
| pydantic-settings | >=2.16.2 |
| python-dotenv | >=1.2.4 |
| uvicorn | >=0.54.0 |

Optional dependencies declared in `pyproject.toml` / `requirements.txt` (install
with `uv add` — see below):

- `pypdf` — PDF text extraction
- `beautifulsoup4` — web article readability (preferred over stdlib fallback)
- `langchain-community` — declared; available if needed
- `langchain-mcp-adapters` — connects the fitness agent to the Node backend's
  OAuth-protected MCP server
- `langchain-text-splitters` — LangChain recursive text splitting (preferred
  over pure-Python fallback)

## Prerequisites

- Python >= 3.12
- [`uv`](https://github.com/astral-sh/uv) package manager
- A running Neo4j instance (default: `bolt://localhost:7687`)

## Environment variables

Copy `.env.example` to `.env` and fill in secrets. Placeholders shown; do not
commit real values:

| Variable | Description | Default |
|---|---|---|
| `GROQ_API_KEY` | Groq API key for LLM extraction | (required) |
| `GROQ_MODEL` | Groq model name | (required) |
| `NEO4J_URI` | Neo4j Bolt URI | `bolt://localhost:7687` |
| `NEO4J_USERNAME` | Neo4j username | `neo4j` |
| `NEO4J_PASSWORD` | Neo4j password | (required) |
| `NEO4J_DATABASE` | Neo4j database name | `neo4j` |
| `PREACHERCLAN_MCP_URL` | Node backend Streamable HTTP endpoint, e.g. `https://api.example.com/mcp` | (unset) |
| `INGESTION_MAX_CONCURRENCY` | Maximum parallel chunk extraction calls | `4` |
| `NEMO_GUARDRAILS_CONFIG` | NeMo Guardrails configuration directory | `config/guardrails` |
| `NVIDIA_NIM_BASE_URL` | OpenAI-compatible NVIDIA NIM safety-model URL | `http://localhost:8000/v1` |
| `APP_NAME` | Application name | `Preacher Clan Fitness Intelligence` |
| `APP_ENV` | Environment | `development` |
| `APP_HOST` | Bind host | `127.0.0.1` |
| `APP_PORT` | Bind port | `8000` |

## Dependency installation

```bash
cd /path/to/lagertha-preacherclan
uv sync
```

If you want PDF and web-article loading with the preferred libraries, install
the optional dependencies (declared in `pyproject.toml`):

```bash
uv add pypdf beautifulsoup4 langchain-text-splitters
```

The pipeline degrades gracefully when these are missing: PDF loading reports a
clear "pypdf not installed" error, web loading falls back to stdlib
`html.parser`, and text splitting falls back to a pure-Python implementation.

## Neo4j startup and schema

Start Neo4j (e.g. via Docker or Neo4j Desktop), then run the FastAPI app:

```bash
uv run uvicorn app.main:app --reload
```

On startup, the lifespan calls `configure_neomodel()` and
`install_schema()` (from `app/db/schema.py`), which installs all Neomodel
indexes and constraints idempotently. No documents are ingested automatically
at startup.

## Ingestion pipeline

Documents are not ingested automatically at startup. Ingestion is available
from Python and through the REST endpoints below.

### Public entry point

```python
from app.ingestion.pipeline import IngestionPipeline, ingest_source

# Convenience wrapper (default pipeline):
result = ingest_source("/path/to/document.pdf")

# Or with custom stages:
pipeline = IngestionPipeline(
    loader=DocumentLoader(),
    splitter=TextSplitter(),
    extractor=GraphExtractor(),
    validator=GraphValidator(),
    persistence=GraphPersistence(),
)
result = pipeline.ingest("https://example.com/article")
```

### REST API endpoint

Ingestion is also available as a REST endpoint (no ingestion happens at
startup; it must be called explicitly):

```bash
# Start the server
uv run uvicorn app.main:app --reload

# Ingest a PDF
curl -X POST "http://127.0.0.1:8000/api/v1/ingest" \
  -H "Content-Type: application/json" \
  -d '{"source": "/path/to/document.pdf"}'

# Ingest a web article
curl -X POST "http://127.0.0.1:8000/api/v1/ingest" \
  -H "Content-Type: application/json" \
  -d '{"source": "https://example.com/article"}'
```

The endpoint is `POST /api/v1/ingest` with a JSON body `{"source": "..."}`.
It returns the full `IngestionResult` report, including `success`,
`persisted_entities`, `persisted_relationships`, `provenance_edges`,
`source_document_uid`, `errors`, and `warnings`. A `500` is returned only for
unexpected server errors; load/validation failures are returned as `200` with
`success=False` and details in `errors`/`warnings`.

For remote uploads use `POST /api/v1/ingest/upload` as `multipart/form-data`
with a `file` field containing a PDF. This avoids requiring the API server to
have a path on the caller's machine. Text extraction preserves page numbers;
chunk extraction uses the shared LangChain structured-output chain and bounded
async concurrency (default 4) so a 128-page training manual is processed as
many small requests instead of one oversized LLM prompt. Concurrency can be
lowered to respect provider rate limits. No LLM response cache is enabled by
default because document text may be private and cache persistence requires an
explicit retention policy.

`ingest(source: str) -> IngestionResult` accepts a local PDF file path or a
publicly accessible HTTP(S) article URL. It returns an `IngestionResult`
dataclass with fields including `success`, `load_ok`, `source_type`,
`title`, `page_count`, `chunk_count`, `extracted_entities`,
`extracted_relationships`, `validated_entities`, `validated_relationships`,
`persisted_entities`, `persisted_relationships`, `provenance_edges`,
`source_document_uid`, `source_key`, `errors`, and `warnings`.

### Supported input formats

- **Local PDF file path** — text is extracted page by page; page markers
  (`[[PAGE N]]`) are embedded so chunks carry page-level provenance. Empty,
  unreadable, or text-free (scanned without OCR) PDFs are handled gracefully.
- **Public article URL** — fetched with `requests`; readable text and title are
  extracted. HTTP failures, inaccessible pages, non-HTML content, and empty
  content are reported as load errors. No authentication, paywall, or
  access-restriction bypass is attempted.

### Pipeline stages

1. Document loading + text extraction (`app/ingestion/document_loader.py`)
2. Text cleaning (`app/ingestion/pipeline.py`)
3. Text chunking with overlap (`app/ingestion/text_splitter.py`)
4. LLM-based entity/relationship extraction constrained to ontology
   (`app/ingestion/graph_extractor.py`), concurrently with a bounded semaphore
5. Validation and normalization (`app/ingestion/graph_validator.py`)
6. Entity deduplication (`app/ingestion/graph_validator.py` +
   `app/ingestion/graph_persistence.py`)
7. Graph persistence (`app/ingestion/graph_persistence.py`)
8. Ingestion result reporting (`app/ingestion/pipeline.py`)

## Graph ontology

## LangChain fitness agent and MCP authentication

The Node backend exposes a Streamable HTTP MCP server at `/mcp` with three
tools: `get_user_context` (`mcp:read:user`), `get_current_workout_split`
(`mcp:read:split`), and `update_workout_split` (`mcp:write:split`). MCP identity
and scopes come from its OAuth 2.1 authorization-code + PKCE access token. The
REST `/auth/login` token is not accepted by MCP. Configure MCP URLs and secrets
in the Node backend as described in that backend's README, then complete OAuth
consent to obtain an MCP access token. Do not store a user token in this
service's environment.

`app.services.fitness_agent.create_fitness_agent(mcp_oauth_access_token)`
creates a LangChain agent with those scoped tools. Provide a token issued for
the current user/grant; the Node MCP server validates it and binds tool
execution to the grant's user. The factory intentionally does not accept a
user ID or a REST token. Keep OAuth refresh/token acquisition in the trusted
client/session layer and pass the current short-lived access token to the
factory. Tool descriptions carry write confirmation, workout replacement,
scope and verified-video requirements. The existing streaming `/api/v1/chat`
route remains the general chat endpoint; connect the authenticated application
session to this factory before exposing account-specific tools through chat.

### NVIDIA NeMo Guardrails and human review

The agent uses NVIDIA NeMo Guardrails `GuardrailsMiddleware` on the LangChain
agent loop. `config/guardrails/config.yml` runs NVIDIA Nemotron content safety
checks on user input and assistant output, plus jailbreak heuristics on input.
Set `NVIDIA_NIM_BASE_URL` to a running NVIDIA NIM content-safety deployment;
the default assumes a local OpenAI-compatible NIM at `http://localhost:8000/v1`.
Guardrail model calls add latency and use the NIM deployment's capacity.

`update_workout_split` is wrapped by LangChain's
`HumanInTheLoopMiddleware`. The agent requires a LangGraph checkpointer and a
stable per-user conversation `thread_id`; when a write is proposed, invocation
pauses and returns interrupt data for the UI to show the user. Resume the same
thread with an explicit `approve`, `edit`, or `reject` decision. Approval is
required in addition to MCP's `mcp:write:split` scope and the backend's own
validation/audit checks. Keep checkpoint storage durable in production so a
pending approval survives process restarts, and scope thread IDs to the
authenticated session.

The helper `invoke_fitness_agent` supports initial calls and decisions. The API
route must expose the returned interrupt for review and resume the same thread;
the existing plain streaming `/api/v1/chat` route does not yet do this wiring.

### Node labels

| Label | Required properties | Unique constraints / indexes | Description |
|---|---|---|---|
| `User` | `name`, `email` | `uid` (unique), `email` (unique) | Application user |
| `Exercise` | `name` | `uid` (unique) | Physical exercise |
| `Workout` | `name` | `uid` (unique) | Collection of exercises |
| `SourceDocument` | `title`, `source_type`, `source_key` | `uid` (unique), `source_key` (unique) | Ingested PDF or article |
| `Muscle` | `name` | `uid` (unique), `name` (unique) | Anatomical muscle |
| `Equipment` | `name` | `uid` (unique), `name` (unique) | Exercise equipment |
| `TrainingPrinciple` | `name` | `uid` (unique), `name` (unique) | Training principle |

### Relationship types (direction: source → target)

| Type | Source | Target | Relationship model | Notes |
|---|---|---|---|---|
| `CONTAINS_EXERCISE` | `Workout` | `Exercise` | `WorkoutExercise` (has `order` property) | Exercise order within workout |
| `TARGETS` | `Exercise` | `Muscle` | — | Muscle targeted by exercise |
| `REQUIRES_EQUIPMENT` | `Exercise` | `Equipment` | — | Equipment required |
| `VARIATION_OF` | `Exercise` | `Exercise` | — | Exercise variation |
| `MENTIONED_IN` | Exercise, Workout, Muscle, Equipment, TrainingPrinciple | `SourceDocument` | — | Source provenance |
| `SUPPORTED_BY` | `TrainingPrinciple` | `SourceDocument` | — | Document supporting a principle |

## Deduplication and source provenance

- **Entity dedup**: Nodes are found or created by canonical `name` within each
  entity type. `Muscle`, `Equipment`, and `TrainingPrinciple` have a
  database-level `unique_index` on `name`. `Exercise` and `Workout` are looked
  up by `name` before creation. Application-level dedup also occurs within a
  single extraction (case-insensitive by normalized name).
- **SourceDocument dedup**: Identified by `source_key` (URL for web articles,
  file path for PDFs). Re-ingesting the same source reuses the existing
  `SourceDocument` node.
- **Provenance**: Every extracted entity connects to its `SourceDocument` via
  `MENTIONED_IN`. `TrainingPrinciple` additionally connects via
  `SUPPORTED_BY`. Chunks carry `chunk_id = "<source>#<index>"` and
  `page_number` (PDFs only). This provides **source-level provenance**.
- **Fact-level traceability**: Individual relationships do **not** store
  chunk-level provenance; provenance is at the source-document level, not the
  individual fact or passage level.

## Running tests

```bash
# All tests
uv run python -m unittest discover -s tests

# Ingestion unit + integration tests only
uv run python -m unittest discover -s tests/ingestion -p "test_*.py"

# Existing service integration tests (real Neo4j)
uv run python -m unittest tests.integration.test_services
```

Test results (against real Neo4j where applicable): **94 tests, all passing**
— 56 ingestion tests (mocked unit tests + Neo4j integration tests) and
38 existing service integration tests. No live Groq or external network calls
are made in any test.

The ingestion integration tests (`tests/ingestion/test_ingestion_integration.py`)
run against a real Neo4j database but mock the document loader and LLM
extractor (no live Groq or network calls). They validate persistence,
deduplication, idempotency, provenance, invalid-relationship rejection,
instructions preservation, property preservation, and required-property/UID
constraints.

## Known limitations

- **No live Groq extraction validated in tests** — integration tests mock the
  LLM extractor; real Groq calls require network access.
- **PDF ingestion not validated end-to-end with real binary PDFs** — tests use
  mocked `LoadedDocument` objects for the PDF path; graceful-error testing
  covers both missing `pypdf` and unreadable PDF files.
- **Exact-name matching only** — entity dedup matches on canonical name
  (case-insensitive); no fuzzy, alias, or semantic matching.
- **Source-level provenance only** — individual facts/relationships do not
  retain chunk-level or passage-level traceability.
- **No REST ingestion endpoint** — pipeline is Python-callable only.
- **No automatic ingestion at startup** — ingestion must be invoked explicitly.
- **Persistence is not transactional** — individual node saves and relationship
  creates are separate Neo4j writes; a mid-run failure can leave partial graph
  data.
- **Concurrency safety not guaranteed** — `Exercise.name` and `Workout.name`
  lack database-level unique indexes; concurrent ingestion of the same name
  could create duplicate nodes (single-process dedup only).

## Project structure (relevant to ingestion)

```
app/
  ingestion/
    __init__.py          # Exports IngestionPipeline, IngestionResult
    document_loader.py   # Stage 1-2: PDF + web loading, text extraction
    text_splitter.py     # Stage 4: chunking
    graph_extractor.py   # Stage 5: LLM extraction (Groq + structured output)
    graph_validator.py   # Stage 6: validation, normalization, dedup
    graph_persistence.py # Stages 7-8: Neo4j persistence, provenance
    pipeline.py          # Stage 9: orchestration + reporting
  models/
    exercise.py          # Exercise node (+ targets, requires_equipment, ...)
    workout.py           # Workout node + WorkoutExercise rel model (order)
    user.py              # User node (existing)
    source_document.py   # SourceDocument node (new)
    muscle.py            # Muscle node (new)
    equipment.py         # Equipment node (new)
    training_principle.py # TrainingPrinciple node (new)
    __init__.py          # Registers all models with Neomodel
  db/
    schema.py            # install_schema() — installs all constraints/indexes
    neomodel_config.py   # configure_neomodel() — binds Neo4j connection
  core/
    config.py            # Settings (env vars)
  llm/
    groq_client.py       # groq_llm — ChatGroq instance
tests/
  ingestion/             # Ingestion unit + integration tests
  integration/           # Existing service integration tests (real Neo4j)
```

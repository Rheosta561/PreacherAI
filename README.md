# Preacher Clan Fitness Agent

FastAPI service for a streaming fitness agent. It combines Groq-hosted chat,
Pinecone-backed RAG over physical activity training PDF(s), schema-selected
hosted embeddings, NVIDIA-hosted Nemotron Safety Guard guardrails,
fitness-focused web search, and the Preacher Clan OAuth-protected MCP tools.
TTS is not part of this service.

## Features

- **Multi-document RAG**: index uploaded PDFs and public web articles into a Pinecone index.
- **Chat API auth**: `x-chatAuth-header` secret header protects all chat endpoints.
- **Knowledge graph ingestion**: separate `/api/v1/ingest/*` endpoints populate Neo4j.
- **Streaming chat**: Server-Sent Events with RAG citations, MCP tool calls, and guardrails.
- **Lagertha**: a female fitness guide with a disciplined, strategic Viking shieldmaiden-inspired voice.

## Setup

Requirements: Python 3.12+, `uv`, a running Preacher Clan backend/MCP server,
a Groq API key, NVIDIA API key for hosted guardrails, and Pinecone API key for
the hosted vector index. NVIDIA embedding inference is used for indexes with a
`dense_vector` schema field; Pinecone integrated embedding is used when the
schema declares a text field with `embed`.

### 1. Configure and start dependencies

From the chat-service root:

```bash
cp .env.example .env
# Edit .env and set GROQ_API_KEY, NVIDIA_API_KEY, PINECONE_API_KEY, and CHAT_AUTH_SECRET. Do not commit .env.
uv sync
```

Start the Preacher Clan backend from its own project using its normal
development command. The backend must have MCP OAuth enabled and reachable at
the URLs configured in `.env`.

Chat inference runs through Groq using `GROQ_MODEL`. RAG embedding behavior is
read from the Pinecone index schema. The index currently configured for this
project declares `chunk_text` with Pinecone integrated model
`llama-text-embed-v2`, so Pinecone embeds indexed and query text. To use hosted
NVIDIA Nemotron 3.5 Embed 1B instead, configure a dense-vector schema field
with dimension `2048` and cosine metric; the service will create passage and
query embeddings through NVIDIA's hosted endpoint. No embedding model is
downloaded locally.

At startup, the service does **not** build the RAG vector index. Use the RAG
index endpoints below to upload PDF bytes or provide a public article URL.
They extract and chunk text, then use the Pinecone Documents API. Create an
index schema with either an integrated `embed` text field or a `dense_vector`
field. The service detects the schema and uses Pinecone's integrated model or
NVIDIA Nemotron accordingly. This is separate from the legacy
`/api/v1/ingest/*` Neo4j graph ingestion API. For chat RAG documents, use
`/api/v1/rag/index/*` only.

The Docker image does **not** contain any PDF asset files or a pre-built
Pinecone index. Configure `PINECONE_API_KEY`, `PINECONE_INDEX_NAME`, and
`PINECONE_NAMESPACE`, then run ingestion against the running container.

### 2. Start the chat API

In a separate terminal, from the chat-service root:

```bash
uv run uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Wait for the service to be ready (check `GET /health`), then index at least one
document before sending chat requests.

### Index a PDF or web article for RAG

PDF indexing accepts a direct multipart file upload, so the service does not
need access to a path on your computer. Web indexing fetches and extracts the
article at a public HTTP(S) URL.

```bash
# Confirm Pinecone credentials and namespace readiness (no secrets returned).
curl -sS http://127.0.0.1:8000/api/v1/rag/index/status

# Index the PDF file or directory configured with RAG_PDF_PATH.
curl -X POST http://127.0.0.1:8000/api/v1/rag/index/configured-pdfs

# Upload and index a local PDF (50 MB maximum)
curl -X POST http://127.0.0.1:8000/api/v1/rag/index/pdf \
  -F "file=@/absolute/path/to/manual.pdf"

# Fetch and index a public web article
curl -X POST http://127.0.0.1:8000/api/v1/rag/index/web \
  -H "Content-Type: application/json" \
  -d '{"url":"https://example.com/article"}'
```

The response reports `success`, `chunks_indexed`, and `already_indexed`.
Repeated indexing of an unchanged source does not add duplicate chunks;
updated article content replaces its prior chunks. Confirm the vector index is
ready with `GET /api/v1/rag/index/status` (`ready: true`) or `GET /health`
(`rag_index_ready: true`). The status endpoint returns the Pinecone backend,
index, namespace, embedding provider/model, configuration state, and vector
count without exposing the API key. NVIDIA hosted embeddings require
`NVIDIA_API_KEY` only when using a `dense_vector` schema field.
Indexing requests and failures are logged by the `app.api.routes.rag_index`
and `app.services.rag_service` loggers; uncaught failures include a traceback.

The `/api/v1/ingest/*` routes are the separate Neo4j graph ingestion pipeline.
They do not populate the Pinecone RAG index.

### Docker

Build and run with Docker:

```bash
docker build -t preacherclan-fitness .
docker run -p 8000:8000 --env-file .env preacherclan-fitness
```

The image contains no PDFs or pre-built index. Upload a PDF and index article
URLs after the container starts. Pinecone stores vectors remotely, so no local
vector volume is needed.
For platforms that assign a dynamic port, the container reads `PORT` at
startup; the local default is `8000`.

## Guardrails

NeMo Guardrails checks each user request before the agent runs and checks the
completed assistant response before any text or tool-result cards are returned.
The NVIDIA hosted classifier enforces a fitness-only scope: exercise, training,
workout planning, non-diagnostic recovery or training nutrition, and supported
Preacher Clan fitness features. Out-of-scope requests and classifier failures
receive a short fitness redirect; they never bypass the gate. Human approval
remains required for workout writes. Guardrails are checked once at each
boundary, rather than on every tool-agent iteration, to limit latency. Each
check times out after `GUARDRAILS_TIMEOUT_SECONDS` (4 seconds by default), and
times out closed.

## Authentication and MCP permissions

### Chat API secret header

Every chat request must include the `x-chatAuth-header` header with a value
matching `CHAT_AUTH_SECRET` from `.env`. Requests without a matching header
receive `401 Unauthorized`.

```bash
curl -X POST http://127.0.0.1:8000/api/v1/chat \
  -H "x-chatAuth-header: $CHAT_AUTH_SECRET" \
  -H "Authorization: Bearer $PREACHERCLAN_ACCESS_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"message":"According to the training manual, what activity guidance applies to adults?","conversation_id":"smoke-1"}'
```

### Preacher Clan login token

Send the normal Preacher Clan login access token as `Authorization: Bearer ...`.
Before opening the stream, chat forwards it to `/mcp/oauth/chat-token`. The
backend validates the user and issues a short-lived read-only MCP token bound
to that user. This enables user profile and current split tools.

Split changes require a separate MCP OAuth grant with `mcp:write:split`. The
frontend can pass that user-consented token in `X-PreacherClan-MCP-Token`. The
chat service asks the backend to validate the token and confirm it belongs to
the same login user. Login alone never grants write access. Writes pause for
Human-in-the-Loop approval and resume with `approval_decision: approve` or
`reject` on the same conversation.

## Context window and automatic compaction

Set `GROQ_CONTEXT_WINDOW_TOKENS` to the context limit the service should
manage. When estimated conversation size reaches
`CONTEXT_COMPACTION_THRESHOLD` of that limit, the service streams
`context_compaction` and `context_compaction_delta` SSE events while Groq
summarizes older turns. It then replaces older checkpoint messages with the
summary, keeps the configured recent turns verbatim, and continues the current
request using the compacted history. The summary remains in the same
user/conversation thread for later turns while this service process is running
(the current LangGraph checkpointer is in memory).

Token use is estimated from message text (roughly four characters per token),
so leave headroom for system instructions, MCP tool schemas, and retrieved
passages. The summarization request also uses Groq inference.

## Chat API and UI event protocol

`POST /api/v1/chat` returns Server-Sent Events. The first event includes the
conversation ID and `schema_version: 1`; all event data is JSON. The frontend
can map typed components to cards, tables, source lists, or other UI views.

### 3. Check readiness and get a user token

After the API reports that startup indexing is complete, check health and
interactive API docs:

```bash
curl -sS http://127.0.0.1:8000/health
open http://127.0.0.1:8000/docs
```

Health should return `"rag_index_ready": true`. Log in through the Preacher Clan
application and export that user's login `accessToken` in the terminal running
the curl commands. The chat service validates this token with the backend; it
does not accept a user ID as a substitute.

```bash
export PREACHERCLAN_ACCESS_TOKEN='<accessToken-from-login>'
```

### 3.5. Ingest documents before chatting

The chat API has no passages to retrieve until you ingest at least one
document. Ingest a local PDF or article URL:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/ingest \
  -H "Content-Type: application/json" \
  -d '{"source": "./Physical_Activity_Guidelines_2nd_edition.pdf"}'

# Or ingest many sources at once:
curl -X POST http://127.0.0.1:8000/api/v1/ingest/batch \
  -H "Content-Type: application/json" \
  -d '{"sources": ["./Physical_Activity_Guidelines_2nd_edition.pdf"]}'
```

Wait for ingestion to complete (check the `success` flag in the response),
then proceed to the smoke tests.

### 4. Smoke-test manual RAG and streaming

This request should stream `conversation`, `status`, `tool_start`, a
`training_references` UI component when the agent searches the PDF, `text_delta`
events, and `done`:

```bash
curl -N -X POST http://127.0.0.1:8000/api/v1/chat \
  -H "x-chatAuth-header: $CHAT_AUTH_SECRET" \
  -H "Authorization: Bearer $PREACHERCLAN_ACCESS_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"message":"According to the training manual, what activity guidance applies to adults? Cite the pages.","conversation_id":"rag-smoke-1"}'
```

`curl -N` keeps the connection open and displays each SSE event as it arrives.
Reuse the returned `conversation_id` on follow-up messages to continue that
conversation.

### 5. Smoke-test fitness web search

Ask for a current evidence-based answer; the agent should call the fitness-only
search tool and emit a `fitness_sources` component with the result URLs:

```bash
curl -N -X POST http://127.0.0.1:8000/api/v1/chat \
  -H "x-chatAuth-header: $CHAT_AUTH_SECRET" \
  -H "Authorization: Bearer $PREACHERCLAN_ACCESS_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"message":"Find current authoritative guidance on warming up before strength training and cite the sources.","conversation_id":"web-search-smoke-1"}'
```

For an exercise-plan change, Lagertha can also call `youtube_video_search` to
find demonstrations. It returns only normalized YouTube watch URLs, and a
search outage does not block a workout update. Saving the plan still requires
the existing user approval step.

### 6. Smoke-test authenticated MCP reads

This should invoke the authenticated MCP tools and emit a `workout_split`
component. The backend resolves the account from the login token:

```bash
curl -N -X POST http://127.0.0.1:8000/api/v1/chat \
  -H "x-chatAuth-header: $CHAT_AUTH_SECRET" \
  -H "Authorization: Bearer $PREACHERCLAN_ACCESS_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"message":"Show my current workout split","conversation_id":"mcp-read-smoke-1"}'
```

### 7. Optional write/Human-in-the-Loop check

Only do this with a dedicated test account and after completing the MCP OAuth
consent flow for `mcp:write:split`. Never use a production account for a write
smoke test. Export the separately granted token:

```bash
export PREACHERCLAN_MCP_TOKEN='<consented-mcp-access-token>'
```

Pass it as `X-PreacherClan-MCP-Token`. The service asks the backend to confirm
that the MCP token is valid and belongs to the same user as the login token.
Request a change using a test split/day, review the `approval_required` proposal,
then resume the same conversation with an explicit decision:

```bash
curl -N -X POST http://127.0.0.1:8000/api/v1/chat \
  -H "x-chatAuth-header: $CHAT_AUTH_SECRET" \
  -H "Authorization: Bearer $PREACHERCLAN_ACCESS_TOKEN" \
  -H "X-PreacherClan-MCP-Token: $PREACHERCLAN_MCP_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"message":"On my test account, replace Monday with 3 sets of bodyweight squats for 10 reps and 3 sets of push-ups for 8 reps. Do not include tutorial videos.","conversation_id":"write-smoke-1"}'
```

If the agent asks a follow-up, answer it in the same conversation. Once it
emits a proposal and `approval_required`, approve or reject it explicitly:

```bash
curl -N -X POST http://127.0.0.1:8000/api/v1/chat \
  -H "x-chatAuth-header: $CHAT_AUTH_SECRET" \
  -H "Authorization: Bearer $PREACHERCLAN_ACCESS_TOKEN" \
  -H "X-PreacherClan-MCP-Token: $PREACHERCLAN_MCP_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"message":"Confirm the reviewed test workout change","conversation_id":"write-smoke-1","approval_decision":"approve"}'
```

Use `"reject"` to decline the pending update. Send both tokens on each chat
request. Login alone grants read-only MCP access. Use HTTPS outside local
development and never put tokens in URLs or logs.

### Ingest multiple documents

Ingest many PDFs or article URLs at once:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/ingest/batch \
  -H "Content-Type: application/json" \
  -d '{"sources": ["./data/manual1.pdf", "./data/manual2.pdf", "https://example.com/article"]}'
```

Each source is ingested independently; a failure on one source does not stop
the others. The response includes per-source results plus aggregate counts.

### Expected SSE events

| Event | Purpose |
|---|---|
| `conversation` | conversation ID and protocol version |
| `status` | agent state such as `thinking` |
| `text_delta` | streamed assistant text |
| `context_compaction` | compaction start/completion and token estimates |
| `context_compaction_delta` | streamed summary text during compaction |
| `tool_start` | tool about to run |
| `ui_component` | typed MCP, RAG, or web-search data |
| `approval_required` | workout change awaiting user approval |
| `done` / `error` | stream completion or generic failure |

UI component names: `profile_card`, `workout_split`, `workout_update`,
`training_references` (page, text, source), and `fitness_sources` (title, URL,
snippet, source host). The `training_references` payload lets the UI display
document citations separately from assistant prose.

## Fitness web search

The `fitness_web_search` tool adds exercise and strength-training context,
limits result volume, and filters results to CDC, HHS, WHO, PubMed/NIH, ACE,
ACSM, NHS, and Mayo Clinic. It uses open-source DDGS without an API key.
Search providers may rate-limit or change; results outside the host allowlist
are discarded.

The `youtube_video_search` tool is reserved for exercise demonstrations. It
requests YouTube-filtered video results, accepts only real 11-character YouTube
video IDs from returned URLs, and emits canonical `youtube.com/watch` links for
the workout card player. It runs off the ASGI event loop and degrades to no
video links if the search provider fails.

NeMo input screening remains enabled. Its hosted output classifier is disabled
because it was rejecting ordinary fitness answers; the agent's fitness-only
system instructions remain in force. Chat traces use a manually managed
Langfuse request span instead of the synchronous LangChain callback, which
avoids detaching OpenTelemetry context tokens across async worker contexts.

## Configuration

| Variable | Purpose | Default |
|---|---|---|
| `PREACHERCLAN_BACKEND_URL` | REST backend for token exchange | `http://localhost:3000` |
| `PREACHERCLAN_MCP_URL` | MCP endpoint | `http://localhost:3000/mcp` |
| `GROQ_API_KEY` | Groq hosted chat API key | Required |
| `GROQ_MODEL` | hosted tool-calling chat model | `llama-3.3-70b-versatile` |
| `GROQ_CONTEXT_WINDOW_TOKENS` | context budget used to trigger compaction | `131072` |
| `CONTEXT_COMPACTION_THRESHOLD` | fraction of context budget that triggers compaction | `0.8` |
| `CONTEXT_KEEP_RECENT_TURNS` | recent user turns kept verbatim after compaction | `4` |
| `CONTEXT_SUMMARY_MAX_TOKENS` | maximum tokens for compacted summary | `1200` |
| `NVIDIA_API_KEY` | NVIDIA hosted guardrail and optional embedding API key | Required for guardrails |
| `NVIDIA_EMBEDDING_MODEL` | embedding model ID | `nvidia/nemotron-3.5-embed-1b` |
| `NVIDIA_EMBEDDING_DIMENSIONS` | expected vector field dimension when using Nemotron | `2048` |
| `NVIDIA_EMBEDDING_BATCH_SIZE` | texts sent per embedding request | `16` |
| `PINECONE_API_KEY` | Pinecone hosted database API key | Required |
| `PINECONE_INDEX_NAME` | existing Pinecone schema index | `preacherclan-fitness-vectors` |
| `PINECONE_NAMESPACE` | namespace used for fitness RAG data | `fitness-knowledge` |
| `RAG_PDF_PATH` | Optional initial PDF path or directory for `initialize_vector_store()` | `Physical_Activity_Guidelines_2nd_edition.pdf` |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | chunking settings in characters | `900` / `120` |
| `RAG_INDEX_CHUNK_BATCH_SIZE` | chunks upserted to Pinecone per batch | `32` |
| `RAG_TOP_K` | retrieved passages per manual search | `4` |
| `INGESTION_MAX_CONCURRENCY` | max concurrent chunk LLM extractions during ingestion | `4` |
| `CHAT_AUTH_SECRET` | secret compared against `x-chatAuth-header` for chat API access | Required |
| `NEMO_GUARDRAILS_CONFIG` | NeMo policy directory | `config/guardrails` |
| `GUARDRAILS_TIMEOUT_SECONDS` | Maximum time for one input or output policy check; timeout blocks the answer | `4` |

`GET /health` reports service and vector-index readiness. The API returns `401`
when the login token is missing or invalid, `401` when the chat auth header is
missing or invalid, `403` when an MCP token is invalid or belongs to a different
user, and `502` when the Preacher Clan backend cannot be reached.

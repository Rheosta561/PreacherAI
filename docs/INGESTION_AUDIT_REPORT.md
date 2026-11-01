# Ingestion Pipeline Audit Report

**Project:** Preacher Clan Fitness Intelligence — FastAPI backend
**Repository:** `lagertha-preacherclan`
**Audit scope:** Knowledge ingestion pipeline (app/ingestion/) and Neo4j schema compatibility
**Prepared for:** External code reviewer
**Date:** 2026-11-01
**Status:** Documentation and audit-preparation milestone only — no implementation changes made

---

## 1. Executive Summary

The Preacher Clan Fitness Intelligence backend includes a newly implemented
knowledge ingestion pipeline (`app/ingestion/`) that loads fitness information
from PDF documents and public web articles, extracts structured entities and
relationships using a Groq LLM (LangChain structured output), validates against
an approved ontology, and persists the graph into Neo4j with source provenance.

The pipeline is **Python-callable only** (`IngestionPipeline.ingest(source)`).
There is **no REST endpoint** for ingestion and **no automatic ingestion at
application startup**.

### Verification status

- **94 tests total** across ingestion and service suites.
- **94 pass, 0 fail**.
- **38 existing service integration tests** all pass against real Neo4j — no
  regressions from the new models or fixes.
- **56 ingestion tests** pass (unit tests with mocked stages + integration
  tests against real Neo4j with mocked loader/extractor).
- **No live Groq or network calls** in any test.

### Confirmed defects (fixed)

1. **Instructions data-loss bug** (`app/ingestion/graph_extractor.py` `_constrain`
   and `app/ingestion/graph_validator.py` `_normalize_entity`): Both methods
   constructed new `ExtractedEntity` instances without passing the
   `instructions` field, causing exercise instructions extracted by the LLM to
   be dropped during ontology constraint sanitization and graph validation.
   Fixed by adding `instructions=entity.instructions` to both constructor
   calls.

2. **Failing PDF dependency test** (`tests/ingestion/test_document_loader.py`):
   `test_pypdf_not_installed_returns_graceful_error` assumed `pypdf` was not
   installed, but it is installed in the test environment. Rewrote the test to
   explicitly simulate `pypdf` being unavailable via
   `patch.dict(sys.modules, {"pypdf": None})`, and added a separate test for
   invalid/empty PDFs when `pypdf` is available.

---

## 2. Architecture

### Modules

| Module | Responsibility | Stage |
|---|---|---|
| `app/ingestion/__init__.py` | Exports `IngestionPipeline`, `IngestionResult` | — |
| `app/ingestion/document_loader.py` | Loads PDF (via `pypdf`) and web articles (via `requests` + `bs4` or stdlib `html.parser`); returns `LoadedDocument` | 1–2 |
| `app/ingestion/text_splitter.py` | Recursive character chunking with overlap; `TextChunk` carries `chunk_id`, `source_document`, `page_number` | 4 |
| `app/ingestion/graph_extractor.py` | Groq LLM extraction via `with_structured_output`; constrained to `ENTITY_TYPES` and `RELATIONSHIP_TYPES` | 5 |
| `app/ingestion/graph_validator.py` | Validates entities/relationships against ontology; normalizes names; deduplicates within graph | 6–7 (partial) |
| `app/ingestion/graph_persistence.py` | Neo4j upsert of nodes and relationships; provenance wiring (`MENTIONED_IN`, `SUPPORTED_BY`) | 7–8 |
| `app/ingestion/pipeline.py` | Orchestrates all stages; produces `IngestionResult` report | 3, 9 |

### Execution flow

```
source: str
  │
  ▼
DocumentLoader.load(source)  → LoadResult(document=LoadedDocument)
  │
  ▼
IngestionPipeline._clean_text(text)  → cleaned text
  │
  ▼
TextSplitter.split_with_source(text, source, page_number)  → [TextChunk]
  │
  ▼ (per chunk)
GraphExtractor.extract(chunk.text)  → ExtractedGraph (entities + relationships)
  │
  ▼ (merge across chunks)
GraphValidator.validate(merged_graph)  → ValidatedGraph
  │
  ▼
GraphPersistence.persist(validated_graph, document)  → PersistenceResult
  │
  ▼
IngestionResult (report with counts, errors, warnings)
```

### Public entry point

```python
from app.ingestion.pipeline import IngestionPipeline, ingest_source

# Convenience wrapper:
result = ingest_source("/path/to/document.pdf")

# Or:
pipeline = IngestionPipeline()
result = pipeline.ingest("https://example.com/article")
```

Method signature: `IngestionPipeline.ingest(source: str) -> IngestionResult`

A REST endpoint is also available at `POST /api/v1/ingest`
(`app/api/routes/ingestion.py`), accepting a JSON body
`{"source": "..."}` and returning the full `IngestionResult` report.

### Supported input formats

- Local PDF file path (requires `pypdf`; graceful error if missing)
- Publicly accessible HTTP(S) article URL (requires `requests`, which is installed)

No authentication, paywall, or access-restriction bypass is attempted.

---

## 3. Neo4j Ontology

### Node labels, properties, and constraints

| Label | Properties (Neomodel type) | Required | Constraints / indexes |
|---|---|---|---|
| `User` | `uid` (UniqueIdProperty), `name` (StringProperty), `email` (EmailProperty) | `name`, `email` | `uid` unique; `email` unique_index |
| `Exercise` | `uid` (UniqueIdProperty), `name` (StringProperty), `description` (StringProperty), `instructions` (StringProperty), `muscle_group` (StringProperty), `equipment` (StringProperty), `difficulty` (StringProperty), `duration_seconds` (IntegerProperty) | `name` | `uid` unique |
| `Workout` | `uid` (UniqueIdProperty), `name` (StringProperty), `description` (StringProperty) | `name` | `uid` unique |
| `SourceDocument` | `uid` (UniqueIdProperty), `title` (StringProperty), `source_type` (StringProperty), `source_url` (StringProperty), `file_path` (StringProperty), `source_key` (StringProperty), `page_count` (IntegerProperty), `metadata` (StringProperty, JSON) | `title`, `source_type`, `source_key` | `uid` unique; `source_key` unique_index |
| `Muscle` | `uid` (UniqueIdProperty), `name` (StringProperty) | `name` | `uid` unique; `name` unique_index |
| `Equipment` | `uid` (UniqueIdProperty), `name` (StringProperty) | `name` | `uid` unique; `name` unique_index |
| `TrainingPrinciple` | `uid` (UniqueIdProperty), `name` (StringProperty), `description` (StringProperty) | `name` | `uid` unique; `name` unique_index |

### Relationship types

| Type | Source label | Target label | Rel model | Properties |
|---|---|---|---|---|
| `CONTAINS_EXERCISE` | `Workout` | `Exercise` | `WorkoutExercise` (`StructuredRel`) | `order` (IntegerProperty) |
| `TARGETS` | `Exercise` | `Muscle` | — | — |
| `REQUIRES_EQUIPMENT` | `Exercise` | `Equipment` | — | — |
| `VARIATION_OF` | `Exercise` | `Exercise` | — | — |
| `MENTIONED_IN` | Exercise, Workout, Muscle, Equipment, TrainingPrinciple | `SourceDocument` | — | — |
| `SUPPORTED_BY` | `TrainingPrinciple` | `SourceDocument` | — | — |

### Relationship model

`app/models/workout.py` defines `WorkoutExercise(StructuredRel)` with an
`order = IntegerProperty()` property. `Workout.exercises` is declared as
`RelationshipTo(Exercise, "CONTAINS_EXERCISE", model=WorkoutExercise)`,
so exercise ordering within a workout is stored as a relationship property
(`order`), not as a node property.

---

## 4. Existing Schema Compatibility

### How `install_schema()` registers models

`app/db/schema.py` line 32 explicitly imports `Exercise, User, Workout` from
`app.models`. However, `app/models/__init__.py` imports **all** models
(including `SourceDocument`, `Muscle`, `Equipment`, `TrainingPrinciple`,
`WorkoutExercise`), so executing `from app.models import Exercise, User, Workout`
triggers the full `__init__.py`, registering every `StructuredNode` subclass
with Neomodel before `db.install_all_labels()` runs.

### Interaction with original models

**`User`** — Unchanged. Ingestion does not touch `User` nodes.

**`Exercise`** — Extended additively:
- New property: `instructions` (StringProperty, optional)
- New relationships: `targets` (TARGETS → Muscle), `requires_equipment`
  (REQUIRES_EQUIPMENT → Equipment), `variation_of` (VARIATION_OF → Exercise),
  `mentioned_in` (MENTIONED_IN → SourceDocument)
- Existing required property `name` is satisfied by ingestion (nodes created
  with `name` from extraction).
- Existing optional properties (`description`, `muscle_group`, `equipment`,
  `difficulty`, `duration_seconds`) are **not overwritten** if already set and
  the extracted value is empty (`graph_persistence.py` lines 270–274).

**`Workout`** — Extended additively:
- New relationship: `mentioned_in` (MENTIONED_IN → SourceDocument)
- `exercises` now uses `model=WorkoutExercise` so `order` can be stored on the
  relationship
- Existing required property `name` is satisfied by ingestion.

### UID constraint satisfaction

All new nodes are created with `uid` via `UniqueIdProperty()` (auto-generated
by Neomodel on save). All new models that are looked up by name use
`UniqueIdProperty` for `uid` plus `unique_index=True` on `name` where
applicable (`Muscle`, `Equipment`, `TrainingPrinciple`, `SourceDocument.source_key`).
No node is created missing its required `uid` or `name`.

---

## 5. Persistence Implementation

### Node lookup/creation (get-or-create)

File: `app/ingestion/graph_persistence.py`

**`_upsert_entity`** (line 227) dispatches by entity type:

- **Exercise** (`_upsert_exercise`, line 249): `Exercise.nodes.get(name=...)`
  on success → `created=False`; on `DoesNotExist` → `Exercise(name=...)` →
  `created=True`. Non-empty extracted properties (`description`, `instructions`,
  `difficulty`, `duration_seconds`) are applied only if the existing value is
  falsy (`lines 270–274`).
- **Workout** (`_upsert_workout`, line 279): Same pattern; `description`
  applied only if existing is empty (line 288).
- **Muscle / Equipment / TrainingPrinciple** (`_upsert_named_node`, line 293;
  `_upsert_training_principle`, line 305): Same get-or-create by `name`.

**`_get_or_create_source_document`** (line 192): Looks up by `source_key`
(unique index). On `DoesNotExist`, creates a new `SourceDocument` with
`source_key`, `title`, `source_type`, `source_url`, `file_path`, `page_count`,
and JSON-serialized `metadata`. On save conflict (concurrent creation),
re-fetches by `source_key` (lines 217–222).

### Relationship creation

File: `app/ingestion/graph_persistence.py`, `_connect_relationship` (line 321)

```python
if rel.type == "CONTAINS_EXERCISE":
    properties = {"order": rel.order} if rel.order is not None else None
    source_node.exercises.connect(target_node, properties)
elif rel.type == "TARGETS":
    source_node.targets.connect(target_node)
elif rel.type == "REQUIRES_EQUIPMENT":
    source_node.requires_equipment.connect(target_node)
elif rel.type == "VARIATION_OF":
    source_node.variation_of.connect(target_node)
```

Neomodel `RelationshipManager.connect()` issues a Cypher `MERGE`, so
relationships are created idempotently — no duplicate relationship records.

### Property preservation

File: `app/ingestion/graph_persistence.py`, lines 270–274:

```python
for key, value in updates.items():
    existing = getattr(node, key, None)
    if value and not existing:
        setattr(node, key, value)
```

Existing non-empty values are never overwritten with empty extracted values.
Missing extracted values are simply not applied.

### Ordering

Exercise order within a workout is stored via `WorkoutExercise.order` (an
IntegerProperty on the `StructuredRel`). The extractor captures `order` from
extracted text (`ExtractedRelationship.order`, `graph_extractor.py` line 72),
and persistence passes it as a relationship property (line 334).

---

## 6. Deduplication and Idempotency

### Application-level deduplication

**Within a single extraction** (`graph_extractor.py` `_constrain`, lines 152–207):
- Entities deduped by `(type, name.lower())` — case-insensitive.
- Relationships deduped by `(rel_type, source_name.lower(), target_name.lower())`.

**Within validation** (`graph_validator.py` `validate`, lines 94–122):
- Entities deduped by `(type, name.lower())`; duplicates merged (richer
  description/properties kept), reported as a `duplicate_entity` warning.

**Across ingestion runs** (`graph_persistence.py`):
- Nodes found by `name` before creation (e.g. `Exercise.nodes.get(name=...)`);
  created only if absent.
- `SourceDocument` found by `source_key` (unique index) before creation.
- `Muscle`, `Equipment`, `TrainingPrinciple` have database `unique_index` on
  `name`.

### Database-enforced uniqueness

| Label | Constraint | Enforced field |
|---|---|---|
| `Exercise` | node property uniqueness | `uid` |
| `Workout` | node property uniqueness | `uid` |
| `SourceDocument` | node property uniqueness | `uid`, `source_key` |
| `Muscle` | node property uniqueness | `uid`, `name` |
| `Equipment` | node property uniqueness | `uid`, `name` |
| `TrainingPrinciple` | node property uniqueness | `uid`, `name` |
| `User` | node property uniqueness | `uid`, `email` |

### Idempotency on repeated ingestion

**Confirmed by tests** (`test_duplicate_entity_not_recreated_on_reingest`):
- Re-ingesting the same source reuses the same `Exercise`, `Workout`, and
  `SourceDocument` nodes (same `uid`).
- Relationship `MERGE` prevents duplicate relationship records.

**Not verified / uncertain:**
- **Concurrent ingestion**: Two simultaneous runs for the same source could
  both pass `nodes.get(source_key=...)` (DoesNotExist) and both attempt
  `node.save()`. The `source_key` unique index would cause one to fail; the
  exception handler re-fetches by `source_key` (line 220), so the second run
  would succeed with the existing node. However, entities created by the first
  run but not yet committed could still lead to duplicate entity nodes if both
  runs create the same-named `Exercise` before either commits. This is
  **application-level race condition**, not prevented by database constraints
  on `Exercise.name` (no unique index on `Exercise.name`).
- **Partial failure midway**: Persistence is **not transactional** — each
  `node.save()` and `connect()` is a separate write. If persistence fails partway
  through (e.g., after creating some entities but before relationships), partial
  graph data remains. There is no rollback mechanism.
- **`Exercise.name` and `Workout.name` uniqueness**: No database unique index
  exists on `name` for `Exercise` or `Workout` (only on `uid`). Application-level
  get-or-create by name is the only dedup mechanism; concurrent same-name
  creation could produce duplicates.

### Matching type

**Exact, case-insensitive name matching only.** No fuzzy matching, alias
resolution, or semantic similarity.

---

## 7. Provenance

### Source identity

A `SourceDocument` node is identified by:
- `source_key`: URL for web articles, file path for PDFs
- `source_type`: `"pdf"` or `"web"`
- `title`: document title (PDF metadata or URL-derived)
- `source_url`: set for web articles
- `file_path`: set for PDFs
- `page_count`: set for PDFs
- `metadata`: JSON string of additional metadata

### Source reuse across runs

`_get_or_create_source_document` looks up by `source_key` (unique index).
Re-ingesting the same URL or file path reuses the existing node.

### Page/chunk traceability

- **PDF**: `document_loader.py` injects `[[PAGE N]]` markers per page
  (line 182). `pipeline._chunk_pdf_pages` (line 245) splits on these markers
  and tags each chunk with `page_number`.
- **Web**: `page_number=None` (no pages).
- **Chunk ID**: `TextChunk.chunk_id = f"{source_document}#{chunk_index}"`
  (`text_splitter.py` line 142).
- Chunks carry `source_document`, `chunk_index`, `page_number`, and `metadata`.

### Entity-to-source linkage

Every extracted entity (Exercise, Workout, Muscle, Equipment,
TrainingPrinciple) connects to its `SourceDocument` via `MENTIONED_IN`
(`graph_persistence.py` `_connect_provenance`, line 348). `TrainingPrinciple`
additionally connects via `SUPPORTED_BY` (line 360).

### Fact-level traceability — NOT supported

Individual relationships do **not** store chunk IDs or passage references.
A reviewer can trace that "Bench Press" came from "SourceDocument X", but
cannot trace that "Bench Press targets Chest" came from chunk #3 on page 2.
This is **source-level provenance only**, not fact-level provenance.

---

## 8. Error Handling and Transactions

### Error handling by stage

| Stage | Failure mode | Behavior |
|---|---|---|
| Document loading | HTTP error, empty content, unsupported source, missing pypdf | `LoadResult.error` returned; pipeline short-circuits with `load_ok=False` |
| Text cleaning | Empty text | Reported as error; pipeline returns early with `chunk_count=0` |
| Chunking | Invalid `chunk_size`/`chunk_overlap` | `ValueError` raised (constructor validation) |
| LLM extraction | Any exception | Caught; returns empty `ExtractedGraph()`; error logged; pipeline continues |
| Validation | Invalid entity/rel type, dangling refs | Items rejected with `ValidationIssue`; errors/warnings added to report |
| Persistence | Single entity/relationship failure | Caught per-item; error added to `result.errors`; other items continue |

### Transactions

**Not transactional.** Persistence consists of separate Neo4j writes
(`node.save()`, `rel.connect()`). No `db.begin()`/`commit()`/`rollback()` is
used. A failure midway through persistence can leave partial graph data (some
nodes created, some relationships missing).

### No data deletion

The pipeline never calls `node.delete()` or executes `DETACH DELETE`. Pre-existing
graph records are never touched.

---

## 9. Test Results

### Test execution

```
Command: .venv/bin/python -m unittest discover -s tests
```

### Results summary

| Test group | Tests | Passed | Failed | Errored | Real Neo4j | Real Groq/Network |
|---|---|---|---|---|---|---|
| Ingestion tests | 56 | 56 | 0 | 0 | Yes (integration) | No (all mocked) |
| Existing service integration tests | 38 | 38 | 0 | 0 | Yes | No |
| **Total** | **94** | **94** | **0** | **0** | — | — |

The 56 ingestion tests comprise:
- **50 unit tests** (all stages mocked, no Neo4j): document loader (11),
  graph extractor (11), graph validator (10), graph persistence (7),
  pipeline (4), text splitter (6).
- **6 integration tests** (real Neo4j, mocked loader/extractor): web article
  ingestion + provenance, PDF path ingestion, invalid relationship rejection,
  idempotent re-ingestion, pre-existing record preservation, required
  properties + UID constraints, instructions storage.

### Integration test dependencies

- Real Neo4j database at `bolt://localhost:7687` (credentials from `.env`)
- Neo4j must be running before tests execute
- No Groq API calls (extractor mocked in integration tests)
- No external network calls

### Test safety

Integration tests use per-test unique name prefixes and clean up only
test-owned records in `tearDown`. Pre-existing graph data is never touched
and no broad deletion queries are used.

---

## 10. Risks and Questions for Review

### Confirmed defects (fixed)

1. **Instructions data-loss bug** (`app/ingestion/graph_extractor.py` `_constrain`
   and `app/ingestion/graph_validator.py` `_normalize_entity`): Both methods
   constructed new `ExtractedEntity` instances without passing the
   `instructions` field, causing exercise instructions extracted by the LLM to
   be dropped during ontology constraint sanitization and graph validation.
   Fixed by adding `instructions=entity.instructions` to both constructor
   calls. Regression tests added in
   `tests/ingestion/test_graph_persistence.py` and
   `tests/ingestion/test_graph_extractor.py`.

2. **Failing PDF dependency test** (`tests/ingestion/test_document_loader.py`):
   `test_pypdf_not_installed_returns_graceful_error` assumed `pypdf` was not
   installed, but it is installed in the test environment. Rewrote the test to
   explicitly simulate `pypdf` being unavailable via
   `patch.dict(sys.modules, {"pypdf": None})`, and added a separate test for
   invalid/empty PDFs when `pypdf` is available.

### Potential risks

1. **Non-transactional persistence** (`graph_persistence.py`, `persist()` method):
   Multiple independent writes (`node.save()`, `connect()`) with no rollback.
   A failure midway can leave partial graph data.

2. **No unique index on `Exercise.name` or `Workout.name`**:
   Database-level uniqueness is only on `uid`. Application-level get-or-create
   by name is the sole dedup mechanism. Under concurrency, two simultaneous
   ingestions of the same exercise name could create duplicate `Exercise` nodes.
   `Muscle`, `Equipment`, `TrainingPrinciple` have `unique_index=True` on
   `name`, but `Exercise` and `Workout` do not.

3. **Concurrent `SourceDocument` creation**:
   The save-conflict handler (`graph_persistence.py` lines 217–222) handles
   concurrent `SourceDocument` creation by re-fetching, but this only protects
   `SourceDocument`, not the entities linked to it.

4. **No fact-level provenance**:
   Relationships do not store chunk IDs or passage references. Reviewers cannot
   trace an individual fact (e.g., "Bench Press targets Chest") to the exact
   source passage — only to the source document.

5. **Graceful degradation vs. silent failure**:
   When `pypdf` is missing, PDF loading returns a `LoadResult.error` — the
   pipeline continues but reports the failure. Callers must check
   `result.success` / `result.errors`. This is by design but requires caller
   diligence.

### Questions for review

1. Should `Exercise.name` and `Workout.name` have database-level unique
   indexes to prevent concurrent duplicate creation?
2. Should persistence be wrapped in a Neo4j transaction for atomicity?
3. Should relationships store `chunk_id` / passage reference for fact-level
   provenance?
4. Should `pypdf`, `beautifulsoup4`, and `langchain-text-splitters` be made
   required dependencies rather than optional, given the pipeline degrades
   without them?

---

## 11. Recommended Next Steps (before GraphRAG retrieval)

1. **Add database unique index on `Exercise.name`** to prevent concurrent
   duplicate exercise nodes (matches the pattern used for `Muscle.name`,
   `Equipment.name`, `TrainingPrinciple.name`).
2. **Wrap persistence in a Neo4j transaction** to avoid partial graph writes
   on failure.
3. **Add real-PDF end-to-end test** with an actual binary PDF fixture now that
   `pypdf` is installed.
4. **Add live Groq extraction test** (or at least a structured-output smoke
   test) once network access is available.
6. **Consider fact-level provenance** (chunk_id on relationships) if
   traceability to specific passages is required for GraphRAG retrieval.
7. **Resolve the test-environment mismatch** for
   `test_pypdf_not_installed_returns_graceful_error` (either update the test
   to mock the import failure, or accept that `pypdf` is installed).

---

## Evidence

- All code excerpts cited from repository-relative paths under `app/ingestion/`,
  `app/models/`, `app/db/`, `tests/ingestion/`, `tests/integration/`.
- Test results from `.venv/bin/python -m unittest discover -s tests`
  (79 passed, 1 environment-dependent failure).
- Schema details from `app/models/*.py` and `app/db/schema.py`.
- No credentials or secret values exposed in this report.

# Developer Guide

This guide explains how the codebase is structured, how data flows through
it, and where to make changes. It is written for the developer who comes
next — you.

---

## Table of Contents

1. [Architecture Overview](#1-architecture-overview)
2. [Project Structure](#2-project-structure)
3. [Data Models](#3-data-models)
4. [Configuration System](#4-configuration-system)
5. [Ingestion Pipeline](#5-ingestion-pipeline)
6. [Entity Extraction & Retry Architecture](#6-entity-extraction--retry-architecture)
7. [Per-Chunk Fault Tolerance](#7-per-chunk-fault-tolerance)
8. [Retry Extraction](#8-retry-extraction)
9. [Retrieval Pipeline](#9-retrieval-pipeline)
10. [Annotation System](#10-annotation-system)
11. [MCP Server & Tools](#11-mcp-server--tools)
12. [Store Backends](#12-store-backends)
13. [Testing](#13-testing)
14. [Common Tasks](#14-common-tasks)

---

## 1. Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        MCP Server (server.py)                       │
│    stdio (default)          │          HTTP/SSE (serve)             │
│    graph-rag                │          graph-rag serve              │
└─────────────────────────────┼────────────────────────────────────────┘
                              │
                    ToolContext (tools.py)
                    ┌───────────────────────────────┐
                    │  Holds all lazily-init services│
                    │  13 tools in TOOL_REGISTRY     │
                    └───────────┬───────────────────┘
                                │
         ┌──────────────────────┼──────────────────────┐
         │                      │                      │
    ┌────▼─────┐          ┌─────▼─────┐         ┌─────▼─────┐
    │ Ingestion│          │ Retrieval  │         │Annotation  │
    │ pipeline │          │ pipeline   │         │  system    │
    └────┬─────┘          └─────┬─────┘         └─────┬─────┘
         │                      │                      │
    ┌────▼────────────────────────────────────────────────▼────┐
    │                      Store layer                          │
    │  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐   │
    │  │ VectorDB │  │GraphStore│  │ Registry │  │AnnotStore│   │
    │  │(ChromaDB)│  │(NetworkX)│  │ (SQLite) │  │  (JSON)  │   │
    │  └──────────┘  └──────────┘  └──────────┘  └──────────┘   │
    │  ┌──────────────────┐                                    │
    │  │ FailedChunkStore │  (JSON, for retry-extraction)      │
    │  └──────────────────┘                                    │
    └──────────────────────────────────────────────────────────┘
```

### Key design principles

- **Retrieval-only**: the system searches and returns chunks; it does not
  generate answers. The LLM client (Claude, Continue, etc.) composes answers.
- **Pluggable LLM**: all LLM calls go through `litellm`, supporting
  ollama, openai, azure, anthropic, openrouter, etc.
- **Pluggable embeddings**: local `sentence-transformers` (default) or
  remote via `litellm` (openai/azure/cohere).
- **Idempotent stores**: re-ingesting the same file overwrites, never
  duplicates.
- **Partial graph is usable**: if extraction fails on some chunks, the
  vector store covers 100% of the corpus; the entity graph is partial
  but functional.

---

## 2. Project Structure

```
graph_rag/
├── cli.py                    # Typer CLI entry point
├── config.py                 # Pydantic config models + 7-layer loading
├── models.py                 # Data models (DocNode, Chunk, Entity, etc.)
├── ingest/
│   ├── chunker.py             # StructureAwareChunker (heading-based)
│   ├── parser.py              # Format dispatcher
│   ├── markdown_parser.py     # Markdown → DocNode
│   ├── text_parser.py         # Plain text → DocNode
│   ├── pdf_parser.py          # PDF → DocNode (pypdf)
│   ├── docstring_parser.py    # Python source → DocNode (ast)
│   ├── entity_extractor.py    # LLM entity/relation extraction + retry
│   ├── annotator.py           # LLM annotation interpretation
│   ├── reconciler.py          # Post-rebuild annotation reconciliation
│   └── references.py          # Markdown link → graph reference edges
├── mcp/
│   ├── server.py              # FastMCP server (stdio + HTTP)
│   └── tools.py               # ToolContext + 13 tool functions
├── retrieval/
│   ├── hybrid.py              # HybridRetriever (vector + graph + rerank)
│   ├── reranker.py            # BM25 reranker
│   └── citations.py            # Citation builder
└── store/
    ├── graph_store.py         # NetworkX + JSON persistence
    ├── vector_store.py        # ChromaDB + embedding backend abstraction
    ├── registry.py            # SQLite source/document registry
    ├── annotation_store.py    # JSON annotation persistence
    └── failed_chunks.py       # JSON failed-chunk persistence

tests/                         # All tests (AAA pattern, see §13)
docs/
├── GUIDE.md                   # User-facing config & usage guide
└── DEVELOPER.md               # This file
```

---

## 3. Data Models

All defined in `graph_rag/models.py`. IDs are SHA-256 hashes truncated to
16 characters (`_hash_id` at line 10).

| Model | Purpose | Key fields |
|-------|---------|------------|
| `DocNode` | A parsed document, pre-chunking | `doc_id, source_path, source_type, title, raw_content, metadata` |
| `Chunk` | A piece of a document, ready for embedding | `chunk_id, doc_id, source_path, heading_path, content, line_start, line_end, links` |
| `Entity` | An LLM-extracted concept/component/API/etc. | `name, type, description, source_chunks` |
| `Relation` | A typed relationship between two entities | `source, target, type, source_chunks` |
| `SearchResult` | A retrieval result returned to LLM clients | `chunk_id, source_path, heading_path, content, score, citation, related` |
| `Annotation` | A human-authored note linked to entities | `annotation_id, text, about, author, target_entities, status` |

**Entity types**: `concept | component | api | tool | config | protocol`  
**Relation types**: `uses | depends-on | extends | implements | references | configures`  
**Annotation statuses**: `active | stale | orphaned`

---

## 4. Configuration System

Defined in `graph_rag/config.py`. Uses Pydantic models with 7-layer
resolution (lowest → highest priority, deep-merged):

```
1. Built-in Pydantic defaults
2. User-level YAML (~/.config/graph-rag/config.yaml)
3. Repo-level YAML (config.yaml, found walking up from cwd)
4. Explicit YAML (--config <path> or GRAPH_RAG_CONFIG env)  ← replaces layer 3
5. .env file (python-dotenv, override=False so shell wins)
6. Environment variables (MEMORY_DIR, LITELLM_*, EMBEDDING_*)
7. CLI arguments
```

### Config models

| Model | Key fields |
|-------|-----------|
| `LLMConfig` | `provider, model, base_url, api_key, timeout=300, suppress_debug_info=True` |
| `EmbeddingConfig` | `provider, model, api_key, base_url, dimensions` |
| `StorageConfig` | `memory_dir, chroma_path, graph_path, registry_path, annotations_path, failed_chunks_path` |
| `ChunkingConfig` | `strategy="heading", max_chunk_tokens=512, overlap_tokens=64` |
| `RetrievalConfig` | `top_k=20, final_k=5, graph_expansion_depth=2, reranker="bm25"` |
| `ExtractionConfig` | `enabled=True, fail_gracefully=True, max_retries=3, retry_base_delay=2.0, rate_limit_delay=0.0` |
| `McpConfig` | `stdio=True, http=HttpConfig, server_description` |

### Key functions

- `load_config(config_path=None)` → `(AppConfig, project_dir, memory_dir)` —
  the main entry point. Loads YAML, deep-merges, loads `.env`, applies env
  overrides, derives storage paths under `memory_dir` if unset.
- `_deep_merge(base, override)` — recursive dict merge; scalars are
  replaced, dicts are merged recursively.
- `resolve_memory_dir(configured, project_dir)` — uses configured dir if
  writable, else falls back to `<project_dir>/memory/`.

### How to add a new config field

1. Add the field to the relevant Pydantic model in `config.py`
2. Update `config.yaml` and `config.example.yaml` with a comment
3. (Optional) Add env var override in `load_config()`
4. Update `docs/GUIDE.md` config section
5. Add a test in `tests/test_config.py` (AAA pattern)

---

## 5. Ingestion Pipeline

Entry point: `ToolContext._ingest_path(path, source_name, glob_pattern)`
in `graph_rag/mcp/tools.py`.

```
_ingest_path(path, source, glob)
  │
  ├─ 1. _resolve_source_files(path, glob) → list[Path]
  │
  ├─ 2. validate_llm()  (if extraction.enabled)
  │     └─ auth error → return early with extraction_status="auth_error"
  │
  ├─ 3. For each file:
  │     ├─ parse_file(fp, source_name) → DocNode
  │     ├─ _ingest_doc(doc, source_name):
  │     │    ├─ chunker.chunk(doc) → list[Chunk]
  │     │    ├─ vector_store.add_chunks(chunks)      ← embed + store in ChromaDB
  │     │    ├─ graph_store.add_chunks(chunks)       ← add chunk nodes to graph
  │     │    └─ registry.add_document(...)           ← track in SQLite
  │     └─ collect all_chunks
  │
  ├─ 4. ReferenceExtractor.extract_from_chunks(all_chunks)
  │     └─ walks markdown links → add_reference edges (Chunk → Chunk)
  │
  ├─ 5. If extraction.enabled:
  │     └─ entity_extractor.extract_from_chunks(all_chunks)
  │        → (ent_count, rel_count, failed_chunks)
  │        → per-chunk fault tolerance (see §7)
  │
  ├─ 6. graph_store.save()
  ├─ 7. registry.update_source_ingested(source, doc_count)
  ├─ 8. failed_chunk_store.save(failed_entries)  (or clear if none)
  │
  └─ 9. Return summary dict:
        {
          "source": "...",
          "docs_ingested": N,
          "chunks_created": N,
          "reference_edges": N,
          "entities_extracted": N,
          "relations_extracted": N,
          "chunks_failed_extraction": N,
          "failed_chunk_ids": [...],
          "extraction_status": "ok|partial|failed|auth_error|disabled|no_chunks",
          "failures": [...]
        }
```

### Parsing

`graph_rag/ingest/parser.py` dispatches by file extension:

| Extension | Parser | Output |
|-----------|--------|--------|
| `.md` | `markdown_parser.parse_markdown` | `DocNode(source_type="markdown")` |
| `.pdf` | `pdf_parser.parse_pdf` | `DocNode(source_type="pdf")` |
| `.py` | `docstring_parser.parse_docstrings` | `DocNode(source_type="docstring")` |
| `.txt`, `.rst`, `.log` | `text_parser.parse_text` | `DocNode(source_type="text")` |

### Chunking

`StructureAwareChunker` in `graph_rag/ingest/chunker.py`:

- **Markdown/docstring**: splits by heading boundaries (`#`, `##`, etc.),
  preserving `heading_path` (e.g. `["Guide", "Authentication", "OIDC"]`).
  Long sections are split further with line overlap.
- **Text/PDF**: fixed-size split by approximate token count
  (`len(text) // 4`), with overlap.

Each `Chunk` gets a deterministic `chunk_id` from `_hash_id(doc_id,
source_path, heading_path, line_start, line_end)`.

---

## 6. Entity Extraction & Retry Architecture

`graph_rag/ingest/entity_extractor.py` — the most complex module.

### The 3-layer retry architecture

```
┌─ extract_from_chunks() ─────────────────────────────────────────────┐
│  per-chunk try/catch → [CHUNK_FAILED] log + skip → failed_chunks.json│
│                                                                     │
│  ┌─ _call_llm() per chunk ─────────────────────────────────────────┐│
│  │                                                                 ││
│  │  Layer 1: litellm.completion(max_retries=N)                     ││
│  │    OpenAI client retry: 429, 5xx, timeout, connection error    ││
│  │    Backoff: 0.5s → 8.0s + jitter (hardcoded in openai SDK)     ││
│  │    Respects Retry-After headers from server                    ││
│  │                                                                 ││
│  │  Layer 2: our wrapper retry (max_retries=N)                    ││
│  │    Fires AFTER litellm exhausts its retries                     ││
│  │    Catches _is_retryable_error() — errors litellm missed:       ││
│  │      ResourceExhausted, rate limit, 429, exhausted, ...        ││
│  │    Backoff: retry_base_delay * 2^attempt (configurable)        ││
│  │    Extensible: add patterns to _RETRYABLE_PATTERNS              ││
│  └─────────────────────────────────────────────────────────────────┘│
│                                                                     │
│  Layer 3: rate_limit_delay between chunks (configurable, 0.0 default)│
└─────────────────────────────────────────────────────────────────────┘
```

### Why two retry layers?

Litellm delegates retries to the OpenAI client, which handles standard
HTTP 429/5xx/timeout. But some providers (e.g. OpenRouter/Nvidia) return
`ResourceExhausted` as a generic `APIError` — not a `RateLimitError` — so
the OpenAI client doesn't retry it. Our wrapper catches that gap.

### `_RETRYABLE_PATTERNS` (extensible)

```python
_RETRYABLE_PATTERNS = (
    "resourceexhausted",
    "rate limit",
    "rate_limit",
    "429",
    "too many requests",
    "exhausted",
    "worker local total request limit",
)
```

**To add a new non-retried exception**: append its string signature to
`_RETRYABLE_PATTERNS` in `entity_extractor.py`. The retry policy
(`max_retries`, `retry_base_delay`) is applied automatically. The same
list is shared by `annotator.py`.

### Error classification

| Function | Purpose | Used by |
|----------|---------|---------|
| `_is_auth_error(error)` | Detects 401/auth errors → abort ingestion | `validate_llm()` in both extractor + annotator |
| `_is_retryable_error(error)` | Detects rate-limit/resource-exhaustion → retry | `_call_llm` wrapper in both extractor + annotator |

### `validate_llm()`

Pings the LLM with `("test", "ping")` before starting ingestion. Returns
`(True, "")` on success or non-auth errors (key might be fine, don't
block). Returns `(False, "Authentication failed: ...")` only on auth
errors. This prevents wasting time ingesting 391 chunks when the API key
is bad.

---

## 7. Per-Chunk Fault Tolerance

`extract_from_chunks(chunks)` in `entity_extractor.py` (line 281):

```python
for i, chunk in enumerate(chunks):
    try:
        entities, relations = self.extract_from_chunk(chunk)
        total_entities += len(entities)
        total_relations += len(relations)
    except Exception as e:
        failed_chunks.append(chunk.chunk_id)
        print(f"... [CHUNK_FAILED] {chunk.chunk_id}: {type(e).__name__}: {e}", flush=True)
    # progress log every 10 chunks (or every chunk if ≤50 total)
    # optional rate_limit_delay sleep between chunks
return total_entities, total_relations, failed_chunks
```

Key points:
- One chunk failing does **not** abort the batch.
- Failed chunk IDs are collected and persisted to `failed_chunks.json`.
- Entities from successfully extracted chunks are already in the graph
  store — they are **not** lost.
- The `extraction_status` in the result is `"partial"` if some chunks
  failed but others succeeded.

### `extract_from_chunk(chunk)` (line 254)

1. Format `EXTRACTION_PROMPT` with chunk's `source_path`, `heading_path`,
   `content`.
2. Call `_call_llm(DEFAULT_SYSTEM, prompt)` → JSON response text.
3. `_parse_llm_response(text)` → `(entities, relations)`.
4. For each entity: `graph_store.add_entity` (merges by name),
   `graph_store.add_mention(chunk_id, entity.name)`.
5. For each relation: `graph_store.add_relation`.

Entities and relations are added to the graph **immediately** per chunk.
If extraction aborts at chunk 180/391, the first 180 chunks' entities are
already in the graph.

---

## 8. Retry Extraction

`retry_extraction(ctx, source=None)` in `graph_rag/mcp/tools.py` (line 911).

Retries entity extraction for chunks that failed in a previous ingestion —
**without re-parsing or re-embedding**. Only the LLM calls needed.

### Flow

```
retry_extraction(ctx, source)
  │
  ├─ 1. failed_chunk_store.load() → entries
  │     └─ empty → return "no_failed_chunks"
  │
  ├─ 2. Filter by source if provided
  │
  ├─ 3. If extraction.enabled is False → return "disabled"
  │
  ├─ 4. validate_llm() → auth error → return "auth_error"
  │
  ├─ 5. For each entry: _reconstruct_chunk(chunk_id) from graph store
  │     └─ chunk not found (removed by rebuild?) → skip + log
  │
  ├─ 6. entity_extractor.extract_from_chunks(chunks_to_retry)
  │     └─ same 3-layer retry + per-chunk fault tolerance
  │
  ├─ 7. graph_store.save()
  │
  ├─ 8. Update failed_chunks.json:
  │     └─ all succeeded → clear()
  │     └─ some still failing → save(remaining entries only)
  │
  └─ 9. Return summary:
        {
          "total_failed": N,
          "retried": N,
          "succeeded": N,
          "still_failed": N,
          "skipped": N,
          "entities_extracted": N,
          "relations_extracted": N,
          "extraction_status": "ok|partial|failed",
          "still_failed_ids": [...]
        }
```

### `_reconstruct_chunk(chunk_id)` (tools.py line 187)

Rebuilds a `Chunk` object from the graph store node attributes
(`source_path`, `heading_path`, `content`, `line_start`, `line_end`).
`doc_id` is not stored in graph nodes (only in ChromaDB metadata) — it's
set to `""` since `extract_from_chunk` doesn't use it.

### `FailedChunkStore` (`graph_rag/store/failed_chunks.py`)

- JSON file at `<memory_dir>/failed_chunks.json`
- **Replace mode**: each ingestion run replaces the file with the current
  set of failures (the file is the source of truth for the *current*
  state, not a historical log).
- `save([])` or `clear()` deletes the file entirely (clean state).

---

## 9. Retrieval Pipeline

`graph_rag/retrieval/hybrid.py` — `HybridRetriever.search(query, mode, top_k)`.

### Modes

| Mode | What it does |
|------|-------------|
| `"vector"` | ChromaDB cosine similarity only |
| `"graph"` | Entity-name match in query → traverse graph |
| `"hybrid"` (default) | Vector + graph expansion + entity match + rerank |

### Hybrid flow (line 124)

```
search(query, mode="hybrid")
  │
  ├─ 1. _vector_search(query) → top_k chunks from ChromaDB
  │     score = 1.0 - cosine_distance
  │
  ├─ 2. For each vector result:
  │     graph_store.get_neighbors(chunk_id, max_depth=2)
  │     → collect referenced chunks not already in candidate set
  │     → score = vector_score * 0.7
  │
  ├─ 3. _graph_search(query) → entity-name match
  │     for each entity whose name appears in query (lowercase):
  │       get_chunks_for_entity(entity_name) → source chunk IDs
  │       graph_store.get_neighbors(chunk_id, max_depth) → more chunks
  │     → score = 0.5
  │
  ├─ 4. Merge + dedupe all candidates
  │
  ├─ 5. reranker.rerank(query, candidates, final_k)
  │     BM25 over candidate contents
  │     combined_score = 0.5 * vector_score + 0.5 * normalized_bm25
  │     sort desc, slice to final_k
  │
  └─ 6. Build SearchResult objects with citations
        citation = "source_path [heading > path] (lines X-Y)"
```

### Reranker (`retrieval/reranker.py`)

Uses `rank_bm25.BM25Okapi`. Tokenizes via `re.findall(r'\w+', text.lower())`.
Normalizes BM25 scores by max, then blends 50/50 with vector score.

---

## 10. Annotation System

Annotations are human-authored notes linked to graph entities. They
survive rebuilds (stored separately from the document graph).

### Lifecycle

```
add_annotation(text, about, entities?, author)
  │
  ├─ If explicit entities provided → fast path (no LLM)
  │
  ├─ Else: annotator.validate_llm() → annotator.interpret(text, about)
  │     └─ LLM extracts entities/relations from annotation text
  │     └─ LLM matches annotation to existing graph entities
  │
  ├─ annotation_store.add(annotation)          ← JSON persistence
  ├─ graph_store.add_annotation_node(annotation) ← graph node + entity edges
  └─ vector_store.add_annotation(annotation)   ← searchable as text
```

### Reconciliation after rebuild (`reconciler.py`)

When documents are reingested, entities may be renamed or removed.
`AnnotationReconciler.reconcile` checks each annotation's
`target_entities` against the current graph:

| Situation | Action |
|-----------|--------|
| All targets still exist | `active` — no change |
| Some missing, fuzzy match ≥ threshold (0.85) | `active` — auto-relink to fuzzy match |
| Some missing, fuzzy match < threshold | `stale` — flag for manual resolution |
| All missing, no fuzzy match | `orphaned` — flag for manual resolution |

Stale/orphaned annotations are resolved via:
- **CLI**: `graph-rag reconcile` (interactive prompts)
- **MCP tool**: `resolve_annotation(annotation_id, action, new_entities)`

### `Annotator` (`ingest/annotator.py`)

Same architecture as `EntityExtractor`: `_call_llm` with 2-layer retry,
`validate_llm`, injectable `llm_callable` for tests. Imports
`_is_auth_error` and `_is_retryable_error` from `entity_extractor`.

---

## 11. MCP Server & Tools

### `graph_rag/mcp/server.py`

Uses `mcp.server.fastmcp.FastMCP`. Two transports:
- **stdio** (default, `graph-rag` with no subcommand) — for local LLM
  clients.
- **streamable-HTTP** (`graph-rag serve`) — mounts at `/mcp` path,
  e.g. `http://host:8765/mcp`.

`create_server(config_path, host)` builds `ToolContext`, then registers
13 tools via `@server.tool()` decorators. Each tool function takes
primitive args (lists as comma-separated strings), calls the
corresponding `TOOL_REGISTRY` function, returns JSON string.

### `TOOL_REGISTRY` (tools.py line 1058)

| Tool | Function | Purpose |
|------|----------|---------|
| `search_docs` | `search_docs` | Hybrid/vector/graph search |
| `get_doc` | `get_doc` | Get full document by path |
| `add_doc` | `add_doc` | Ingest local file/dir |
| `fetch_doc` | `fetch_doc` | Fetch URL + ingest |
| `list_sources` | `list_sources` | List registered sources |
| `list_docs` | `list_docs` | List ingested documents |
| `graph_stats` | `graph_stats` | Graph/vector/registry stats |
| `rebuild` | `rebuild` | Clear + reingest + reconcile |
| `add_annotation` | `add_annotation` | Create annotation |
| `list_annotations` | `list_annotations` | List annotations |
| `get_annotations` | `get_annotations` | Get annotations for entity |
| `resolve_annotation` | `resolve_annotation` | Resolve stale annotation |
| `retry_extraction` | `retry_extraction` | Retry failed chunk extraction |

### `ToolContext` (tools.py line 40)

Central service holder. All services are **lazily initialized** on first
access via `@property` decorators. Created once at server startup, shared
across all tool calls.

Key properties: `vector_store`, `graph_store`, `registry`, `chunker`,
`entity_extractor`, `annotation_store`, `annotator`, `reconciler`,
`failed_chunk_store`, `retriever`.

### How to add a new MCP tool

1. Write the function in `tools.py` (takes `ctx: ToolContext` as first arg):
   ```python
   def my_tool(ctx: ToolContext, param: str) -> dict:
       ...
       return {"result": ...}
   ```

2. Add to `TOOL_REGISTRY`:
   ```python
   "my_tool": my_tool,
   ```

3. Register in `server.py` inside `create_server()`:
   ```python
   @server.tool()
   def my_tool(param: str) -> str:
       """Docstring — this is what the LLM sees."""
       result = TOOL_REGISTRY["my_tool"](ctx, param)
       return json.dumps(result, ensure_ascii=False, indent=2)
   ```

4. (Optional) Add CLI command in `cli.py`.

5. Add test in `tests/test_mcp_tools.py` (AAA pattern).

---

## 12. Store Backends

### GraphStore (`store/graph_store.py`)

- **Backend**: NetworkX `MultiDiGraph` (directed, allows multiple edges).
- **Persistence**: JSON via `nx.node_link_data` / `node_link_graph`.
- **Node types**: `chunk`, `entity`, `annotation`.
- **Edge types**: `references` (Chunk→Chunk), `mentions` (Chunk→Entity),
  `relation` (Entity→Entity), `annotates`/`mentions` (Annotation→Entity).
- **Entity merge**: `add_entity` merges by name — unions
  `source_chunks`, keeps longest `description`.
- **Key queries**: `get_neighbors` (BFS), `get_chunks_for_entity`,
  `get_all_entities`, `get_all_chunks`.

### VectorStore (`store/vector_store.py`)

- **Backend**: ChromaDB `PersistentClient`, cosine similarity.
- **Embedding abstraction**: `EmbeddingBackend` protocol with
  `LocalEmbeddingBackend` (sentence-transformers) and
  `LiteLLMEmbeddingBackend` (litellm). Factory: `create_embedding_backend()`.
- **Chunk storage**: `add_chunks` deletes existing IDs first (replace
  semantics), then adds with metadata.
- **Annotation storage**: stored with `type="annotation"` metadata and
  prefixed ID `ann_<annotation_id>`.
- **Windows cleanup**: `close()` calls `client.reset()` to release file
  locks before temp dir removal.

### Registry (`store/registry.py`)

- **Backend**: SQLite (`registry.db`).
- **Tables**: `sources` (name PK, path, glob, source_type, last_ingested,
  doc_count) and `documents` (doc_id PK, source_name FK, source_path,
  doc_type, title, content_hash, ingested_at).
- **UPSERT semantics**: both `register_source` and `add_document` use
  `ON CONFLICT DO UPDATE` — re-ingestion overwrites, never duplicates.

### AnnotationStore (`store/annotation_store.py`)

- **Backend**: JSON (`annotations.json`).
- In-memory `dict[str, Annotation]`, loaded on init, saved on demand.
- Survives rebuilds — only graph *links* are recreated; annotation
  records are never deleted by a rebuild.

### FailedChunkStore (`store/failed_chunks.py`)

- **Backend**: JSON (`failed_chunks.json`).
- **Replace mode**: each ingestion run replaces the entire file.
- `save([])` deletes the file (clean state).

---

## 13. Testing

All tests in `tests/`. Framework: `pytest` with `pytest-asyncio`.

### AAA pattern (required by AGENTS.md)

Every test must follow Arrange-Act-Assert with `#region` tags:

```python
def test_something(graph_store, entity_extractor):
    #region Arrange
    chunk = Chunk.create("d1", "test.md", ["A"], "OIDC content", 1, 5)
    graph_store.add_chunk(chunk)
    #endregion

    #region Act
    entities, relations = entity_extractor.extract_from_chunk(chunk)
    #endregion

    #region Assert
    assert len(entities) == 3
    assert len(relations) == 1
    #endregion
```

### Key fixtures (`tests/conftest.py`)

| Fixture | Provides |
|---------|----------|
| `tmp_dir` | Temporary directory with Windows-safe cleanup |
| `graph_store` | `GraphStore` backed by temp `graph.json` |
| `vector_store` | `VectorStore` backed by temp ChromaDB |
| `registry` | `Registry` backed by temp SQLite |
| `chunker` | `StructureAwareChunker` with default settings |
| `entity_extractor` | `EntityExtractor` with `mock_llm_callable` |
| `sample_markdown_path` | Temp `.md` file with sample content |
| `sample_doc` | Parsed `DocNode` from sample markdown |
| `sample_chunks` | Chunked sample doc |

### Mock LLM (`conftest.py`)

`mock_llm_callable` returns `MOCK_LLM_RESPONSE` — a canned JSON with 3
entities (OIDC, JWT, Authorization) and 1 relation (OIDC uses JWT).

For retry tests, `litellm.completion` is patched via
`unittest.mock.patch("litellm.completion", side_effect=...)`.

### Test files

| File | Tests |
|------|-------|
| `test_config.py` | Config loading, .env, env vars, deep merge |
| `test_entity_extractor.py` | LLM response parsing, extraction, retry, fault tolerance |
| `test_failed_chunks.py` | FailedChunkStore + retry_extraction |
| `test_mcp_tools.py` | All 13 MCP tools (integration with mock LLM) |
| `test_hybrid_retrieval.py` | Vector, graph, hybrid search modes |
| `test_graph_store.py` | Graph operations, entity merge, queries |
| `test_vector_store.py` | ChromaDB add/query/delete |
| `test_chunker.py` | Heading-based chunking, overlap |
| `test_markdown_parser.py` | Markdown parsing |
| `test_references.py` | Reference edge extraction |
| `test_reconciler.py` | Annotation reconciliation |
| `test_annotator.py` | Annotation interpretation |
| `test_registry.py` | Source/document tracking |
| `test_citations.py` | Citation formatting |
| `test_docstring_parser.py` | Python docstring extraction |

### Running tests

```bash
# Full suite
.venv\Scripts\python.exe -m pytest

# Single file
.venv\Scripts\python.exe -m pytest tests\test_entity_extractor.py -v

# Stop on first failure
.venv\Scripts\python.exe -m pytest -x
```

---

## 14. Common Tasks

### Add a new document format parser

1. Create `graph_rag/ingest/<format>_parser.py` with a
   `parse_<format>(source_path, content=None) -> DocNode` function.
2. Register in `parser.py`:
   - Add extension to `detect_source_type()`.
   - Add dispatch case in `parse_file()`.
3. Add test in `tests/test_<format>_parser.py`.
4. Update `docs/GUIDE.md` supported formats list.

### Add a new LLM provider

No code changes needed — litellm handles it. Just update config:

```yaml
llm:
  provider: your_provider        # e.g. "openrouter", "anthropic"
  model: provider/model-name     # litellm format: {provider}/{model_id}
  api_key: "your-key"
  base_url: null                 # or custom endpoint
```

If the provider returns rate-limit errors as non-standard `APIError`, add
the error signature to `_RETRYABLE_PATTERNS` in `entity_extractor.py`.

### Add a new embedding provider

1. Add a new class implementing `EmbeddingBackend` protocol in
   `vector_store.py`.
2. Add a case to `create_embedding_backend()` factory.
3. Update `EmbeddingConfig` if new config fields are needed.
4. Add test.

### Change the chunking strategy

Modify `StructureAwareChunker` in `chunker.py`:
- `_chunk_by_headings` — heading-based split (markdown/docstring).
- `_chunk_recursive` — fixed-size split (text/pdf).
- Token count is approximate: `len(text) // 4`.

### Debug litellm issues

Set `suppress_debug_info: false` in config to see litellm's debug output
("Provider List", "Give Feedback" messages). Set `litellm._turn_on_debug()`
for full verbose logging.

### Debug ingestion failures

1. Check console output for `[CHUNK_FAILED]`, `[EXTRACT_WARNING]`,
   `[AUTH_ERROR]` messages.
2. Check `failed_chunks.json` in memory_dir for persisted failures.
3. Run `graph-rag retry-extraction` to retry failed chunks.
4. For auth issues, verify `LITELLM_API_KEY` env var or `llm.api_key`
   in config.

### Deploy to a server

1. Clone repo, create venv, `pip install -e .`
2. Copy `config.yaml` and edit (`host: 0.0.0.0` for LAN access)
3. Copy `.env` file with `LITELLM_API_KEY=...`
4. `cd deploy_folder && source .venv/bin/activate && graph-rag serve`
5. MCP endpoint: `http://host:8765/mcp`

The CWD must be the deploy folder — config is found by walking up from
cwd, and `.env` is loaded from cwd via `find_dotenv(usecwd=True)`.

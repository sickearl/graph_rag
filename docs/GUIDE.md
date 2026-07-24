# graph-rag Guide

Graph-based RAG documentation memory with hybrid vector + graph retrieval,
structure-aware chunking, LLM-based entity extraction, and an MCP server
interface for LLM clients.

---

## Table of Contents

1. [Overview](#1-overview)
2. [Installation](#2-installation)
3. [CLI](#3-cli)
4. [MCP Server](#4-mcp-server)
5. [MCP Tools](#5-mcp-tools)
6. [Annotations](#6-annotations)
7. [Configuration](#7-configuration)
8. [Environment Variables](#8-environment-variables)
9. [LLM Providers](#9-llm-providers)
10. [Embedding Providers](#10-embedding-providers)
11. [Storage](#11-storage)

---

## 1. Overview

graph-rag indexes local documentation (Markdown, plain text, PDF, Python
docstrings) into a hybrid store combining:

- **Vector store** (ChromaDB) — semantic similarity search
- **Graph store** (NetworkX + JSON) — entity/relation graph with cross-reference edges
- **Registry** (SQLite) — source and document metadata
- **Annotation store** (JSON) — human-authored notes linked to graph entities

Retrieval is hybrid: vector search finds candidate chunks, graph expansion
pulls related chunks via entity/relation edges, and a BM25 reranker orders
the final results. The system is retrieval-only (no answer generation).

An MCP server exposes 12 tools so an LLM client (Claude, OpenCode, etc.)
can search, ingest, and annotate documents.

### Architecture

```
                    ┌──────────────┐
   CLI / MCP ──────►│  ToolContext  │
                    └──────┬───────┘
           ┌──────────────┼──────────────┐
           ▼              ▼              ▼
    ┌─────────────┐ ┌──────────┐ ┌────────────┐
    │ VectorStore │ │GraphStore│ │  Registry  │
    │  (ChromaDB) │ │(NetworkX)│ │  (SQLite)  │
    └─────────────┘ └──────────┘ └────────────┘
           │              │
           ▼              ▼
    ┌─────────────┐ ┌──────────────┐
    │  Embeddings  │ │ Annotations  │
    │ (sbert/API)  │ │  (JSON file) │
    └─────────────┘ └──────────────┘
```

### Ingestion pipeline

```
File → Parser → DocNode → Chunker → Chunks
                                      ├──► VectorStore (embeddings)
                                      ├──► GraphStore (chunk nodes)
                                      ├──► ReferenceExtractor (cross-ref edges)
                                      └──► EntityExtractor (LLM → entities + relations)
```

---

## 2. Installation

```bash
git clone <repo-url> graph-rag
cd graph-rag

python -m venv .venv
.\.venv\Scripts\activate          # Windows
# source .venv/bin/activate       # Linux/macOS

pip install -e ".[dev]"
```

This installs the `graph-rag` entry point and all dependencies. The `.[dev]`
extra includes pytest and development tools.

> **Important:** Use `pip install -e .` (editable mode). With a regular
> `pip install .`, changes from `git pull` are **not** live — the installed
> package in `site-packages/` is a frozen copy. Editable mode links to your
> repo source, so `git pull` is immediately effective without reinstalling.

### Requirements

- Python 3.12+
- The embedding model (`all-MiniLM-L6-v2`, ~80 MB) is downloaded
  automatically from HuggingFace on first use and cached locally.
- An LLM provider for entity extraction (Ollama by default, or any
  litellm-supported provider). Can be disabled via `extraction.enabled: false`.

### Running without activating the venv

If you prefer not to activate the virtualenv (e.g. for service scripts or
remote sessions), invoke the binary or module directly via the venv path:

**Linux/macOS:**

```bash
# Entry point script
.venv/bin/graph-rag serve
.venv/bin/graph-rag ingest --source project-docs

# Python module form (note the underscore in the module name)
.venv/bin/python -m graph_rag.cli serve
.venv/bin/python -m graph_rag.cli ingest --source project-docs
```

**Windows:**

```powershell
# Entry point script
.\.venv\Scripts\graph-rag.exe serve
.\.venv\Scripts\graph-rag.exe ingest --source project-docs

# Python module form
.\.venv\Scripts\python.exe -m graph_rag.cli serve
.\.venv\Scripts\python.exe -m graph_rag.cli ingest --source project-docs
```

Both forms are equivalent — the entry point script is just a thin wrapper
around `python -m graph_rag.cli`. The module name is `graph_rag` (underscore),
not `graph-rag` (hyphen) — hyphens are not valid in Python module names.

---

## 3. CLI

All commands accept `--config <path>` (or `-c`) as a global option **before**
the subcommand:

```bash
graph-rag --config /path/to/config.yaml <subcommand>
```

> Without an activated venv, prefix the commands with the venv path:
> `.venv/bin/graph-rag` (Linux) or `.\.venv\Scripts\graph-rag.exe` (Windows).
> See [Installation](#2-installation) for details.

### Commands

| Command | Description |
|---|---|
| `graph-rag` | Start MCP **stdio** server (default, no subcommand) |
| `graph-rag serve` | Start MCP **HTTP** server on configured host:port |
| `graph-rag ingest --source <name>` | Ingest documents from a registered source |
| `graph-rag rebuild [--source <name>]` | Clear and reingest (all or one source) |
| `graph-rag retry-extraction [--source <name>]` | Retry entity extraction for previously failed chunks |
| `graph-rag search "<query>"` | Search the documentation memory |
| `graph-rag stats` | Show graph and vector store statistics |
| `graph-rag list-sources` | List all registered sources |
| `graph-rag list-docs [--source <name>]` | List ingested documents |
| `graph-rag reconcile` | Interactively resolve stale annotations |

### Examples

```bash
# Ingest from a source defined in config.yaml
graph-rag ingest --source project-docs

# Search with default hybrid mode
graph-rag search "how does authentication work"

# Vector-only search, top 10 results
graph-rag search "configuration options" --top-k 10 --mode vector

# Rebuild everything
graph-rag rebuild

# Rebuild a single source
graph-rag rebuild --source project-docs

# View stats
graph-rag stats
```

#### `ingest` options

```
--source <name>   Source name to ingest (must be in config.yaml)  [required]
--path <path>     Override source path from config
```

#### `search` options

```
--top-k <int>     Number of results (default: 5)
--mode <str>      Search mode: hybrid | vector | graph (default: hybrid)
```

#### `reconcile` (interactive)

After a rebuild, some annotation entity links may be stale. The `reconcile`
command iterates over each stale/orphaned annotation and prompts:

```
[1/3] "This API was deprecated in v2"
  About: deprecation notice
  Missing entities: OldAPI
  Suggested: "NewAPI" (confidence: 0.92)

  [r]elink  [k]eep orphaned  [d]elete  [s]kip
  Choice [s]:
```

- **r** — relink to a (suggested) entity
- **k** — keep as orphaned (status = orphaned)
- **d** — delete the annotation permanently
- **s** — skip (default)

---

## 4. MCP Server

graph-rag exposes an MCP server with two transports:

### stdio (default)

No subcommand — just run `graph-rag`:

```bash
graph-rag
# or with explicit config:
graph-rag --config /path/to/config.yaml
```

Output: `Starting MCP stdio server...`

Use this for local agent integration (stdin/stdout communication).

### HTTP (streamable-http)

```bash
graph-rag serve
```

Output:
```
Starting MCP HTTP server on 127.0.0.1:8765...
```

The server uses the streamable-http transport and mounts at the `/mcp` path.

### Connecting from an MCP client

| Client | URL |
|---|---|
| Local stdio | `graph-rag` (command) |
| Local HTTP | `http://127.0.0.1:8765/mcp` |
| Remote HTTP | `http://<host>:<port>/mcp` |

> **Important:** The `/mcp` suffix is required for HTTP connections. Connecting
> to `http://127.0.0.1:8765` (without `/mcp`) will fail.

### Server description

The `server_description` config field controls the instructions string sent
to LLM clients during MCP discovery. It tells the model what the server does
and how to use its tools.

```yaml
mcp:
  # null → uses built-in default instructions
  server_description: null
```

To prepend or append custom context while keeping the default tool guide,
use `${default}`:

```yaml
mcp:
  server_description: "Access to the RDNet technical archive. ${default}"
```

When `server_description` is `null`, the built-in default is used:

> Graph-based RAG documentation memory. Use search_docs to find relevant
> documentation chunks with citations. Use add_doc to ingest local files,
> fetch_doc for web URLs, list_sources/list_docs to browse the corpus,
> graph_stats for store statistics, and rebuild to reingest. Use
> add_annotation to attach human-authored notes to entities,
> list_annotations/get_annotations to browse them, and resolve_annotation
> to fix stale links after a rebuild.

### LAN access

To allow connections from other machines:

1. Set `mcp.http.host: 0.0.0.0` in `config.yaml`
2. Open the port in your firewall (e.g. Windows: `netsh advfirewall firewall add rule name="graph-rag" dir=in action=allow protocol=TCP localport=8765`)

---

## 5. MCP Tools

12 tools are registered on the MCP server. All return JSON strings.

### Document tools

| Tool | Parameters | Description |
|---|---|---|
| `search_docs` | `query: str`, `top_k: int = 5`, `mode: str = "hybrid"` | Hybrid/vector/graph search; returns ranked chunks with citations |
| `get_doc` | `source_path: str` | Get full document content and metadata by path |
| `add_doc` | `path: str`, `source_name: str = "ad-hoc"`, `recursive: bool = True` | Ingest a local file or directory |
| `fetch_doc` | `url: str`, `source_name: str = "web"` | Fetch a URL, extract content (trafilatura), and ingest |
| `list_sources` | — | List all registered sources with doc counts and timestamps |
| `list_docs` | `source: str = ""` | List all ingested documents, optionally filtered by source |
| `graph_stats` | — | Graph/vector/registry/annotation statistics |
| `rebuild` | `source: str = ""` | Clear and reingest; auto-reconciles annotations |
| `retry_extraction` | `source: str = ""` | Retry entity extraction for chunks that failed in a previous ingestion |

### Annotation tools

| Tool | Parameters | Description |
|---|---|---|
| `add_annotation` | `text: str`, `about: str`, `entities: str = ""`, `author: str = "user"` | Create an annotation linked to entities |
| `list_annotations` | `status: str = ""` | List annotations (filter: active/stale/orphaned) |
| `get_annotations` | `entity: str` | Get all annotations linked to an entity |
| `resolve_annotation` | `annotation_id: str`, `action: str`, `new_entities: str = ""` | Resolve a stale annotation (relink/keep_orphaned/delete) |

> **Note:** In the MCP interface, `entities` and `new_entities` are
> comma-separated strings (e.g. `"EntityA,EntityB"`). In the Python API
> (`ToolContext`), they are `list[str]`.

### Example: `search_docs` result

```json
{
  "query": "how does authentication work",
  "mode": "hybrid",
  "result_count": 3,
  "results": [
    {
      "citation": "docs/auth.md#overview",
      "content": "Authentication is handled via OAuth 2.0...",
      "score": 0.8421,
      "source_path": "docs/auth.md",
      "heading_path": ["Authentication", "Overview"],
      "line_start": 1,
      "line_end": 28,
      "related": ["docs/auth.md#token-refresh", "docs/api.md#auth-header"]
    }
  ]
}
```

### Example: `graph_stats` result

```json
{
  "graph": {
    "nodes": 142,
    "edges": 87,
    "chunks": 56,
    "entities": 34,
    "annotations": 5
  },
  "vector_store": {
    "chunks": 56
  },
  "registry": {
    "sources": 2,
    "documents": 12
  },
  "annotations": {
    "total": 5
  }
}
```

### Example: `rebuild` result

```json
{
  "rebuilt_sources": 1,
  "results": [
    {
      "source": "project-docs",
      "files_found": 12,
      "docs_ingested": 12,
      "chunks_created": 56,
      "reference_edges": 23,
      "entities_extracted": 34,
      "relations_extracted": 18,
      "failures": []
    }
  ],
  "reconciliation": {
    "annotations_total": 5,
    "annotations_valid": 3,
    "annotations_auto_relinked": 1,
    "annotations_stale": 1,
    "annotations_orphaned": 0,
    "stale_details": [
      {
        "annotation_id": "ann_abc123",
        "text": "This API was deprecated in v2",
        "about": "deprecation notice",
        "missing_entities": ["OldAPI"],
        "suggested_matches": [
          {"missing": "OldAPI", "suggested": "NewAPI", "confidence": 0.92}
        ],
        "status": "stale"
      }
    ],
    "auto_relinked": [
      {"annotation_id": "ann_def456", "old": "ConfigV1", "new": "ConfigV2"}
    ]
  }
}
```

---

## 6. Annotations

Annotations are human-authored notes linked to entities in the graph. They are
embedded for vector search and stored in a separate `annotations.json` file
(not cleared by rebuild).

### Creating annotations

Two paths:

1. **Explicit entities (fast path, no LLM call):** Provide entity names directly.

   ```
   add_annotation(
     text="This API was deprecated in v2, use NewAPI instead",
     about="deprecation of OldAPI",
     entities="OldAPI,NewAPI"
   )
   ```

2. **LLM-assisted (no explicit entities):** The LLM interprets the `about`
   context and annotation text to:
   - Extract new entities and relations from the text
   - Match against existing graph entities to determine `target_entities`

   ```
   add_annotation(
     text="The config system was redesigned in v3",
     about="config redesign"
   )
   ```

### Annotation lifecycle

```
                  add_annotation
                        │
                        ▼
                   status: active
                        │
                    rebuild
                        │
               ┌────────┴────────┐
               ▼                 ▼
        auto-relink         stale/orphaned
      (>= 0.85 match)            │
               │                 ▼
        status: active     resolve_annotation
                              │
                   ┌──────────┼──────────┐
                   ▼          ▼          ▼
              relink    keep_orphaned   delete
              (active)   (orphaned)   (deleted)
```

### Reconciliation

After a `rebuild`, document-derived entities may have changed. The reconciler
(`AnnotationReconciler`) checks each annotation's `target_entities` against
the current graph:

- **Auto-relink:** If a missing entity has a fuzzy match
  (`difflib.SequenceMatcher` ratio >= `annotations.relink_threshold`, default
  `0.85`), the annotation is automatically relinked to the new entity name.
- **Stale:** If some entities have no high-confidence match but suggestions
  exist (ratio < 0.85), the annotation is flagged as `stale`.
- **Orphaned:** If no candidates are found at all, the annotation is marked
  `orphaned`.

### Resolving stale annotations

Two resolution paths:

1. **CLI (interactive):** `graph-rag reconcile` — prompts for each stale
   annotation (see [CLI](#3-cli)).

2. **MCP (agent-driven):** The `rebuild` tool returns `stale_details` in its
   result. An LLM agent can then call `resolve_annotation` for each:

   ```
   resolve_annotation(
     annotation_id="ann_abc123",
     action="relink",
     new_entities="NewAPI"
   )
   ```

   Actions:
   - `relink` — update target entities and set status to `active` (requires
     `new_entities`)
   - `keep_orphaned` — set status to `orphaned` (entity links removed)
   - `delete` — permanently remove the annotation from all stores

### Listing annotations

```
list_annotations(status="stale")
```

```json
{
  "annotation_count": 1,
  "annotations": [
    {
      "annotation_id": "ann_abc123",
      "text": "This API was deprecated in v2",
      "about": "deprecation notice",
      "author": "user",
      "target_entities": ["OldAPI"],
      "created_at": "2025-07-14T10:30:00Z",
      "status": "stale"
    }
  ]
}
```

---

## 7. Configuration

Configuration is layered (lowest → highest priority, deep-merged):

| Layer | Source | Priority |
|---|---|---|
| 1 | Built-in Pydantic defaults | lowest |
| 2 | User-level: `~/.config/graph-rag/config.yaml` (Linux) or `%APPDATA%/graph-rag/config.yaml` (Windows) | |
| 3 | Repo-level: `config.yaml` found by walking up from cwd | |
| 4 | Explicit: `--config <path>` or `GRAPH_RAG_CONFIG` env var (replaces layer 3) | |
| 5 | `.env` file (loaded via python-dotenv from cwd) | |
| 6 | Environment variables (`MEMORY_DIR`, `LITELLM_*`, `EMBEDDING_*`) | |
| 6 | CLI arguments | highest |

Nested dicts are merged recursively. Lists (e.g. `sources.local`) are replaced
entirely, not concatenated.

### YAML sections

```yaml
llm:
  provider: ollama          # ollama | openai | azure | anthropic | openrouter | ...
  model: llama3.1
  base_url: http://localhost:11434
  api_key: null
  timeout: 300
  suppress_debug_info: true # silence litellm stdout noise (default)

embedding:
  provider: sentence-transformers   # sentence-transformers | openai | azure | cohere
  model: all-MiniLM-L6-v2
  api_key: null                     # for remote providers
  base_url: null                    # for Azure or custom endpoints
  # dimensions: 384                  # auto-detected from model

storage:
  memory_dir: null          # null → fallback to <project_dir>/memory/
  # chroma_path, graph_path, registry_path, annotations_path
  # are derived at runtime from memory_dir if not set

chunking:
  strategy: heading         # heading | fixed | recursive
  max_chunk_tokens: 512
  overlap_tokens: 64

retrieval:
  top_k: 20                 # candidates from vector search
  final_k: 5                # results returned
  graph_expansion_depth: 2
  reranker: bm25            # bm25 | none

extraction:
  enabled: true             # true: full hybrid (vector + entity graph)
                            # false: vector-only mode (no LLM, fast ingestion)
  fail_gracefully: true     # if true, errors don't crash ingestion
  max_retries: 3            # retries on rate limit / transient errors (litellm + our wrapper)
  retry_base_delay: 2.0     # base delay (seconds) for our exponential backoff
  rate_limit_delay: 0.0     # delay (seconds) between LLM calls; set >0 for free-tier models

annotations:
  relink_threshold: 0.85   # fuzzy match threshold for auto-relink

mcp:
  stdio: true
  server_description: null   # null → built-in default; use ${default} to include it
  http:
    enabled: true
    host: 127.0.0.1
    port: 8765

sources:
  local:
    - name: project-docs
      path: ./docs
      glob: "**/*.md"
```

---

## 8. Environment Variables

Environment variables override YAML config values (layer 6). They can be set
in the shell, or loaded from a `.env` file (layer 5, see [below](#env-file)).

### `.env` file

graph-rag automatically loads a `.env` file from the **current working
directory** (the folder where you run `graph-rag`), searching upward through
parent directories if not found in the CWD itself.

This is convenient for deployment: place `config.yaml` and `.env` together
in the deploy folder, `cd` into it, activate the venv, and run:

```bash
cd /opt/graph-rag
source .venv/bin/activate
graph-rag serve
```

Both `config.yaml` and `.env` are found from the CWD — no path arguments
needed. The `--config` option is not required.

**Precedence** (highest → lowest):

1. CLI args (`--config`, etc.)
2. Shell env vars (exported in the terminal)
3. `.env` file (loaded by python-dotenv)
4. `config.yaml` (layered: user → repo/explicit)
5. Built-in defaults

Shell env vars **take precedence** over `.env` values (`override=False`).
This lets you override `.env` settings temporarily from the shell without
editing the file.

**Example `.env`:**

```bash
# LLM
LITELLM_PROVIDER=openrouter
LITELLM_MODEL=deepseek/deepseek-chat
LITELLM_API_KEY=sk-or-v1-xxxxx

# Embedding (local, no API key needed)
EMBEDDING_PROVIDER=local
EMBEDDING_MODEL=all-MiniLM-L6-v2

# Storage
MEMORY_DIR=/data/graph-rag-memory
```

A template with all supported variables is in [`.env.example`](../.env.example).

> **Note:** The `.env` file is **optional**. All configuration can be done
> via `config.yaml` alone. The `.env` file is useful for secrets (API keys)
> that should not be committed to version control.

### Storage

| Variable | Overrides | Description |
|---|---|---|
| `MEMORY_DIR` | `storage.memory_dir` | Path to the memory store directory |
| `GRAPH_RAG_CONFIG` | — | Explicit config file path (replaces repo-level config) |
| `XDG_CONFIG_HOME` | — | User config directory (Linux/macOS, affects layer 2) |

### LLM

| Variable | Overrides | Description |
|---|---|---|
| `LITELLM_PROVIDER` | `llm.provider` | Provider name (ollama, openai, azure, ...) |
| `LITELLM_MODEL` | `llm.model` | Model name |
| `LITELLM_API_KEY` | `llm.api_key` | API key for the provider |
| `LITELLM_BASE_URL` | `llm.base_url` | Base URL for the provider endpoint |

### Embedding

| Variable | Overrides | Description |
|---|---|---|
| `EMBEDDING_MODEL` | `embedding.model` | Embedding model name |
| `EMBEDDING_PROVIDER` | `embedding.provider` | Provider (sentence-transformers, openai, ...) |
| `EMBEDDING_API_KEY` | `embedding.api_key` | API key for remote embedding providers |
| `EMBEDDING_BASE_URL` | `embedding.base_url` | Base URL for Azure or custom endpoints |

> **Note:** Empty or whitespace-only env vars are ignored (the YAML value is
> kept). Not all YAML fields have an env var equivalent — fields like
> `llm.timeout`, `retrieval.top_k`, `chunking.*`, and `mcp.*` can only be set
> via YAML.

### Example: env-var-only configuration

```bash
export LITELLM_PROVIDER=openrouter
export LITELLM_MODEL=z-ai/glm-5.2
export LITELLM_API_KEY=sk-or-v1-xxxxx
export EMBEDDING_MODEL=all-MiniLM-L6-v2
export MEMORY_DIR=/data/graph-rag-memory

graph-rag ingest --source project-docs
graph-rag
```

---

## 9. LLM Providers

The LLM is used for **entity extraction** (during ingestion) and **annotation
interpretation** (when no explicit entities are provided). It is NOT used for
answer generation (the system is retrieval-only).

All providers are accessed via [litellm](https://github.com/BerriAI/litellm).
The `provider` value maps to litellm's model routing.

### Ollama (default, local)

```yaml
llm:
  provider: ollama
  model: llama3.1
  base_url: http://localhost:11434
  api_key: null
```

Or via env vars:
```bash
export LITELLM_PROVIDER=ollama
export LITELLM_MODEL=llama3.1
export LITELLM_BASE_URL=http://localhost:11434
```

### OpenAI

```yaml
llm:
  provider: openai
  model: gpt-4o
  base_url: null            # uses OpenAI default
  api_key: sk-xxxxx        # or set LITELLM_API_KEY
```

### OpenRouter

```yaml
llm:
  provider: openrouter
  model: z-ai/glm-5.2
  base_url: null            # uses OpenRouter default
  api_key: sk-or-v1-xxxxx  # or set LITELLM_API_KEY
```

### Azure

```yaml
llm:
  provider: azure
  model: gpt-4o
  base_url: https://my-resource.openai.azure.com
  api_key: xxxx            # or set LITELLM_API_KEY
```

### Anthropic

```yaml
llm:
  provider: anthropic
  model: claude-sonnet-4-20250514
  base_url: null
  api_key: sk-ant-xxxxx    # or set LITELLM_API_KEY
```

### Extraction modes

The `extraction.enabled` flag controls whether the LLM is used for entity and
relation extraction during ingestion. This determines whether graph-rag
operates in **full hybrid mode** (vector + graph) or **vector-only mode**.

#### Full hybrid mode (default, `enabled: true`)

```yaml
extraction:
  enabled: true
```

The LLM is called once per chunk to extract entities (concepts, components,
APIs, tools, configs, protocols) and their relationships (uses, depends-on,
extends, implements, references, configures). These populate the graph store
with entity nodes and relation edges, enabling graph-based retrieval and
graph expansion during hybrid search.

**What's active:**
- Vector search (ChromaDB embeddings)
- Entity/relation graph (LLM-extracted)
- Cross-reference edges (link-based, no LLM)
- Hybrid search (`mode: "hybrid"`) — vector candidates + graph expansion
- Graph search (`mode: "graph"`) — traverse entity/relation edges
- Annotations with LLM-assisted target resolution

**Cost:** one LLM call per chunk. A 261-chunk PDF generates 261 calls. With
a paid model at ~30s per call, that's ~2 hours. Use `rate_limit_delay` and
`max_retries` to handle rate limits (see [Rate limit handling](#rate-limit-handling)).

#### Vector-only mode (`enabled: false`)

```yaml
extraction:
  enabled: false
```

Disables LLM entity extraction entirely. No LLM calls during ingestion —
only local embeddings are generated. Ingestion is fast (seconds, not minutes).

**What's still active:**
- Vector search (ChromaDB embeddings) — full semantic search
- Cross-reference edges (link-based, no LLM) — chunks linked by markdown
  headings and explicit references
- Hybrid search (`mode: "hybrid"`) — vector candidates + chunk-level graph
  expansion via reference edges
- Annotations with explicit entity names (fast path, no LLM required)

**What's disabled:**
- No entity nodes in the graph (only chunk nodes + reference edges)
- Graph search (`mode: "graph"`) is degraded — few entity-level edges to
  traverse
- Annotations without explicit entities fail — `add_annotation` without
  the `entities` parameter requires the LLM to interpret targets

**When to use vector-only mode:**
- No LLM provider available (or want to avoid API costs)
- Fast ingestion needed (large document sets, CI/CD pipelines)
- Vector search is sufficient for your use case
- Entity graph is not needed for retrieval quality

#### LLM authentication validation (`enabled: true` only)

When `extraction.enabled: true`, the system validates the LLM API key
**before** starting ingestion by sending a minimal ping prompt. If
authentication fails, ingestion is aborted immediately:

```
09:51:37 Validating LLM API key...
09:51:55 [AUTH_ERROR] LLM API key validation failed. Ingestion aborted.
09:51:55 Authentication failed: OpenrouterException - No cookie auth credentials found
09:51:55 Set LITELLM_API_KEY env var or llm.api_key in config.
```

This prevents wasting time ingesting files when the key is bad. The result
JSON includes `extraction_status: "auth_error"`.

Non-auth errors (rate limit, network) do **not** abort ingestion — the key
might be fine, just transiently unavailable. Extraction proceeds with
per-chunk fault tolerance (see [Per-chunk fault tolerance](#per-chunk-fault-tolerance)).

#### Graceful failure (`fail_gracefully: true`)

With `fail_gracefully: true` (default), LLM errors during extraction are
caught and logged — the batch continues without crashing:

```
09:56:32 [EXTRACT_WARNING] APIError: ResourceExhausted: rate limit reached
```

The result JSON includes `extraction_status` indicating the outcome:

| Status | Meaning |
|---|---|
| `ok` | Extraction completed successfully (all chunks) |
| `partial` | Some chunks failed extraction; others succeeded |
| `auth_error` | API key invalid — ingestion aborted |
| `disabled` | `extraction.enabled: false` — skipped |
| `failed` | Extraction failed completely — `entities_extracted: 0` |
| `no_chunks` | No chunks to process |

Set `fail_gracefully: false` to raise on any extraction error (useful for
CI/CD where you want to catch issues early).

#### Per-chunk fault tolerance

When a chunk fails extraction after all retries (rate limit, connection
reset, timeout, etc.), it is logged and **skipped** — the remaining chunks
are still processed:

```
17:26:46 [CHUNK_FAILED] abc123 (docs/guide.md): APIError: peer closed connection
17:26:46 [EXTRACT] 181/391 — entities=540, relations=120, failed=1
17:26:55 [EXTRACT_PARTIAL] 3 chunk(s) failed extraction
```

Failed chunk IDs are persisted to `<memory_dir>/failed_chunks.json` for
later retry (see [Retry extraction](#retry-extraction)).

The ingestion result JSON includes:

```json
{
  "extraction_status": "partial",
  "entities_extracted": 1170,
  "relations_extracted": 280,
  "chunks_failed_extraction": 3,
  "failed_chunk_ids": ["abc123", "def456", "ghi789"]
}
```

A partial graph is fully usable — vector search covers 100% of chunks;
only entity graph expansion is limited to successfully extracted chunks.

### Rate limit handling

Entity extraction calls the LLM **once per chunk**. Large documents can
generate hundreds of calls, which may exceed rate limits on free-tier or
shared models (e.g. OpenRouter `:free` models typically allow ~32 concurrent
requests).

Three mechanisms mitigate this:

1. **Litellm retry** — `max_retries` is passed directly to
   `litellm.completion()`, which delegates to the OpenAI client's built-in
   retry with exponential backoff + jitter (0.5s → 8.0s cap). Retries
   cover rate limit (429), 5xx server errors, connection resets, and
   timeouts. The backoff timing is managed by litellm and respects
   `Retry-After` headers sent by the server.

2. **Our wrapper retry** — some providers (e.g. OpenRouter/Nvidia)
   return `ResourceExhausted` as a generic `APIError` instead of a
   standard `RateLimitError`. Litellm's built-in retry doesn't recognize
   these, so we add a wrapper that catches them and retries with our own
   exponential backoff (`retry_base_delay * 2^attempt`). The wrapper
   fires **after** litellm exhausts its own retries. To add new
   non-retried exceptions, append to `_RETRYABLE_PATTERNS` in
   `entity_extractor.py`.

3. **Delay between calls** — `rate_limit_delay` adds a fixed delay (in
   seconds) between consecutive LLM calls during extraction. Set to `0.0`
   (default) for local models with no limits, or `1.0`–`2.0` for free-tier
   remote models.

```yaml
extraction:
  max_retries: 3
  retry_base_delay: 2.0   # our wrapper backoff (litellm uses its own)
  rate_limit_delay: 1.0   # 1s between calls → 261 chunks ≈ 4.5 min
```

> **Warning:** Free tier models on OpenRouter (with `:free` suffix) have
> aggressive rate limits. A 261-chunk document with `rate_limit_delay: 1.0`
> takes ~4.5 minutes. For production use, choose a paid model or reduce the
> chunk count (`chunking.max_chunk_tokens`).

### Suppressing litellm debug output

Litellm prints debug messages to stdout (e.g. "Provider List",
"Give Feedback / Get Help") which can pollute the stdio MCP protocol.
Set `suppress_debug_info: true` (default) to silence this:

```yaml
llm:
  suppress_debug_info: true   # default, silences litellm stdout noise
```

### Retry extraction

When extraction fails for some chunks (after all retries), the failed
chunk IDs are persisted to `<memory_dir>/failed_chunks.json`. You can
retry extraction for only those chunks without re-ingesting the entire
source — no re-parsing, no re-embedding, only the LLM calls needed.

**CLI:**

```bash
# Retry all failed chunks
graph-rag retry-extraction

# Retry only chunks from a specific source
graph-rag retry-extraction --source project-docs
```

**MCP tool:**

```
retry_extraction(source?: str)
```

**What it does:**

1. Reads `failed_chunks.json`
2. Reconstructs `Chunk` objects from the graph store (no re-parsing)
3. Validates LLM auth before retrying
4. Re-runs entity extraction with the same fault tolerance
5. Updates `failed_chunks.json`: removes succeeded chunks, keeps still-failing ones

**Result JSON:**

```json
{
  "total_failed": 15,
  "retried": 14,
  "succeeded": 12,
  "still_failed": 2,
  "skipped": 1,
  "entities_extracted": 36,
  "relations_extracted": 8,
  "extraction_status": "partial",
  "still_failed_ids": ["id1", "id2"]
}
```

Chunks that no longer exist in the graph store (removed by a rebuild) are
skipped and logged:

```
17:30:15 [SKIP] abc123 not found in graph store (removed?)
```

The `failed_chunks.json` file is managed in **replace mode**: each
ingestion run replaces the file with the current set of failures. A
successful `retry-extraction` run clears the file entirely.

---

## 10. Embedding Providers

Embeddings convert text chunks into vectors for semantic similarity search.

### sentence-transformers (default, local)

```yaml
embedding:
  provider: sentence-transformers
  model: all-MiniLM-L6-v2
```

- The model is downloaded automatically from HuggingFace on first use (~80 MB).
- Cached at `~/.cache/huggingface/hub/` (Linux/macOS) or
  `%USERPROFILE%\.cache\huggingface\hub\` (Windows).
- No API key required.
- Other local models: `BAAI/bge-small-en`, `thenlper/gte-small`, etc.

### OpenAI embeddings

```yaml
embedding:
  provider: openai
  model: text-embedding-3-small
  api_key: sk-xxxxx        # or set EMBEDDING_API_KEY
```

### Azure embeddings

```yaml
embedding:
  provider: azure
  model: text-embedding-3-small
  base_url: https://my-resource.openai.azure.com
  api_key: xxxx            # or set EMBEDDING_API_KEY
```

### Cohere embeddings

```yaml
embedding:
  provider: cohere
  model: embed-english-v3.0
  api_key: xxxx            # or set EMBEDDING_API_KEY
```

> **Note:** The vector dimensions are auto-detected from the model on first
> use. You can override with `embedding.dimensions` if needed, but mismatched
> dimensions will cause ChromaDB errors.

---

## 11. Storage

The memory store contains all indexed data:

```
<memory_dir>/
├── chroma/            # ChromaDB vector store (chunks + annotations)
├── graph.json         # NetworkX graph (chunks, entities, relations, annotations)
├── registry.db       # SQLite registry (sources, documents)
└── annotations.json   # Human-authored annotations (survives rebuild)
```

### Resolution order

1. If `storage.memory_dir` is set (YAML or `MEMORY_DIR` env var), use that
   path. Must be writable.
2. If not set or not writable, fall back to `<project_dir>/memory/` where
   `project_dir` is the directory of the highest-priority config file (or cwd
   if no config file was found).

### Notes

- **`annotations.json` is NOT cleared by `rebuild`.** Only the graph links
  are recreated during reconciliation. The annotation text and metadata
  persist.
- **ChromaDB file locks on Windows:** the vector store calls
  `client.reset()` on close to release locks. If you encounter lock errors,
  ensure no other process is accessing the `chroma/` directory.
- To move the memory store, set `MEMORY_DIR` or `storage.memory_dir` to the
  new path. Existing data is not migrated — reingest with
  `graph-rag rebuild`.

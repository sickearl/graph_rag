# Session Log — graph-rag Documentation Memory

**Date:** 2026-07-07
**Project:** `C:\Devel\genai\graph-rag`
**Goal:** Build a graph-based RAG documentation memory with hybrid retrieval and MCP server interface

---

## Decisions Made

### Architecture: Path C (Custom System)
- Doc-aware chunking (heading boundaries, not generic text splitting)
- Cross-reference graph (markdown links → graph edges)
- LLM-based entity/relation extraction (pluggable provider via litellm)
- Native MCP server (8 tools, stdio + HTTP/SSE)
- Granular citations (`source_path#heading (lines X-Y)`)

### Tech Stack
| Component | Choice | Rationale |
|---|---|---|
| Language | Python 3.12 | Per AGENTS.md rule 4 (venv required) |
| Vector store | ChromaDB | File-based, zero server, single-user |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`) | Local, free, no API key |
| Graph store | NetworkX + JSON | In-memory, file-persisted, no server |
| LLM interface | litellm | Pluggable: Ollama/OpenAI/Azure/Anthropic via config |
| MCP server | FastMCP (mcp SDK) | stdio + HTTP/SSE out of the box |
| Markdown parsing | markdown-it-py | Heading hierarchy extraction |
| HTML parsing | trafilatura | For `fetch_doc` tool (external URLs) |
| PDF parsing | pypdf | Text extraction with page metadata |
| Docstring parsing | Python `ast` | Module/class/function docstrings → structured text |
| Reranker | rank-bm25 | BM25 over candidate contents |
| CLI | typer | `ingest`, `rebuild`, `serve`, `search`, `stats` commands |
| Config | pydantic + YAML | Type-safe settings with env overrides |

### Memory Storage
- `config.yaml: storage.memory_dir: null` → falls back to `<project_dir>/memory/`
- Override via `MEMORY_DIR` env var or config value
- `config.py` derives `chroma_path`, `graph_path`, `registry_path` from resolved `memory_dir`
- `memory/` is gitignored

### Out of Scope (intentionally)
- Multimodal content (images, tables) — text only for v1
- Web crawling / scheduled external crawls — use `fetch_doc` for one-off URLs
- Generation (RAG composition) — retrieval-only
- Authentication on HTTP server — local-only

---

## Implementation Phases (all complete)

### Phase 1: Scaffold
- `pyproject.toml` with all dependencies
- `.venv` virtual environment
- `config.py` — `load_config()`, `resolve_memory_dir()` with fallback
- `models.py` — `DocNode`, `Chunk`, `Entity`, `Relation`, `SearchResult` dataclasses
- `config.yaml`, `.env.example`, `.gitignore`, `README.md`
- `docs/sample.md` — example documentation for testing
- `cli.py` — typer-based CLI

### Phase 2: Parsers
- `ingest/parser.py` — format dispatcher (detects by extension)
- `ingest/markdown_parser.py` — title extraction (first H1), heading counts, line metadata
- `ingest/text_parser.py` — plain text wrapper with filename-derived title
- `ingest/pdf_parser.py` — pypdf text extraction with page break separators
- `ingest/docstring_parser.py` — AST-based extraction of module/class/function docstrings with signatures

### Phase 3: Chunker
- `ingest/chunker.py` — `StructureAwareChunker`
- Splits at heading boundaries for markdown/docstring
- Preserves `heading_path` (list of headings from root to section)
- Tracks `line_start` / `line_end` for citations
- Extracts outbound markdown links per chunk
- Falls back to recursive character splitting for text/PDF

### Phase 4: Stores
- `store/vector_store.py` — ChromaDB wrapper (`add_chunks`, `query`, `get_by_ids`, `delete_by_doc`, `clear`, `close`)
- `store/graph_store.py` — NetworkX MultiDiGraph + JSON persistence
  - Node types: `Chunk`, `Entity`
  - Edge types: `references` (Chunk→Chunk), `mentions` (Chunk→Entity), `relation` (Entity→Entity)
  - `get_neighbors()` for graph expansion, `get_chunks_for_entity()` for entity-based search
- `store/registry.py` — SQLite registry (`sources`, `documents` tables)

### Phase 5: References + Entity Extractor
- `ingest/references.py` — `ReferenceExtractor`
  - Resolves anchor links (`#heading`) to target chunks via normalized heading comparison
  - Resolves relative file links (`other.md`, `other.md#section`) to chunks from that document
  - Hyphens-as-spaces normalization (markdown anchor convention)
- `ingest/entity_extractor.py` — `EntityExtractor`
  - LLM-based extraction via litellm (pluggable provider)
  - Injectable callable for testing (mock LLM)
  - Parses JSON responses (handles code fences, trailing text)
  - Adds entities, mention edges, and relation edges to graph

### Phase 6: Retrieval
- `retrieval/hybrid.py` — `HybridRetriever`
  - 3 modes: `hybrid` (vector + graph + entity), `vector` (vector only), `graph` (entity-based)
  - Vector search → graph expansion (depth configurable) → entity match → merge + dedupe
- `retrieval/reranker.py` — BM25 reranking (combines vector score + normalized BM25)
- `retrieval/citations.py` — `build_citation()` formats `source_path [heading > path] (lines X-Y)`

### Phase 7: MCP Server
- `mcp/tools.py` — `ToolContext` (lazy-initialized stores) + 8 tool functions
- `mcp/server.py` — FastMCP server, 8 tools registered, stdio + HTTP/SSE
- `cli.py` — full CLI: `ingest`, `rebuild`, `serve`, `search`, `stats`, `list-sources`, `list-docs`

### MCP Tools
| Tool | Args | Returns |
|---|---|---|
| `search_docs` | `query`, `top_k=5`, `mode="hybrid"` | Ranked chunks with citations + related |
| `get_doc` | `source_path` | Full doc content + metadata |
| `add_doc` | `path`, `source_name="ad-hoc"`, `recursive=True` | Ingestion summary |
| `fetch_doc` | `url`, `source_name="web"` | Fetch+parse external URL, ingest |
| `list_sources` | — | All registered sources |
| `list_docs` | `source=""` | All documents (optionally filtered) |
| `graph_stats` | — | Node/edge/entity/chunk counts |
| `rebuild` | `source=""` | Clear + reingest |

### Phase 8: Tests
- 84 tests, all follow AAA pattern with `#region Arrange/Act/Assert` (per AGENTS.md rule 1)
- Mock LLM in entity extractor tests (no real API calls)
- `tmp_path` fixtures with Windows file-lock retry logic
- Test files: `test_config.py`, `test_markdown_parser.py`, `test_docstring_parser.py`, `test_pdf_parser.py`, `test_chunker.py`, `test_references.py`, `test_entity_extractor.py`, `test_vector_store.py`, `test_graph_store.py`, `test_registry.py`, `test_hybrid_retrieval.py`, `test_citations.py`, `test_mcp_tools.py`

---

## Test Results
```
83 passed, 1 skipped in 80.57s
```
- 1 skipped: `test_parses_simple_pdf` (needs `reportlab` to generate a test PDF)

---

## How to Use

### 1. Activate the venv
```powershell
cd C:\Devel\genai\graph-rag
.\.venv\Scripts\activate
```

### 2. Configure the LLM (for entity extraction)
Edit `config.yaml`:
```yaml
llm:
  provider: ollama          # or openai, azure, anthropic
  model: llama3.1
  base_url: http://localhost:11434
  api_key: null
```

### 3. Ingest local docs
```powershell
python -m graph_rag.cli ingest --source project-docs
```

### 4. Search from CLI
```powershell
python -m graph_rag.cli search "how to configure OIDC"
```

### 5. Start MCP server (for LLM clients)
```powershell
# stdio mode (for OpenCode, Claude Desktop, etc.)
python -m graph_rag.cli serve

# HTTP mode
python -m graph_rag.cli serve --http

# With explicit config (instance-specific)
python -m graph_rag.cli serve --config D:/configs/instance-b.yaml
```

### 6. Add to OpenCode MCP config
```json
{
  "mcpServers": {
    "graph-rag": {
      "command": "C:\\Devel\\genai\\graph-rag\\.venv\\Scripts\\python.exe",
      "args": ["-m", "graph_rag.cli", "serve"]
    }
  }
}
```

### 7. Scaling: multiple instances (layered config)
Config layers (lowest → highest priority, deep-merged):
1. Built-in defaults (Pydantic models in `src/config.py`)
2. User-level config (`~/.config/graph-rag/config.yaml` or `%APPDATA%/graph-rag/config.yaml`)
3. Repo-level config (`<repo>/config.yaml`, auto-discovered by walking up from cwd)
4. Explicit config (`--config <path>` or `GRAPH_RAG_CONFIG` env var; replaces layer 3)
5. Env vars (`MEMORY_DIR`, `EMBEDDING_MODEL`, `LITELLM_*`)
6. CLI args (highest)

```powershell
# Instance A — repo config + memory in <repo>/memory/
python -m graph_rag.cli ingest --source project-docs

# Instance B — same repo, different config + memory
python -m graph_rag.cli --config D:/configs/instance-b.yaml ingest --source project-docs

# Instance C — env-var driven
$env:GRAPH_RAG_CONFIG = "D:/configs/instance-c.yaml"
$env:MEMORY_DIR = "D:/memory-c"
python -m graph_rag.cli ingest --source project-docs

# Agent config pointing to instance B
{
  "mcpServers": {
    "graph-rag-b": {
      "command": "python",
      "args": ["-m", "graph_rag.cli", "serve", "--config", "D:/configs/instance-b.yaml"]
    }
  }
}
```

Nested dicts are merged recursively; lists (e.g. `sources.local`) are replaced entirely.

---

## Project Structure
```
graph-rag/
├── pyproject.toml
├── README.md
├── .gitignore
├── .env.example
├── config.yaml
├── SESSION.md              ← this file
├── src/src/
│   ├── __init__.py
│   ├── config.py
│   ├── models.py
│   ├── cli.py
│   ├── ingest/
│   │   ├── __init__.py
│   │   ├── parser.py
│   │   ├── markdown_parser.py
│   │   ├── text_parser.py
│   │   ├── pdf_parser.py
│   │   ├── docstring_parser.py
│   │   ├── chunker.py
│   │   ├── references.py
│   │   └── entity_extractor.py
│   ├── store/
│   │   ├── __init__.py
│   │   ├── vector_store.py
│   │   ├── graph_store.py
│   │   └── registry.py
│   ├── retrieval/
│   │   ├── __init__.py
│   │   ├── hybrid.py
│   │   ├── reranker.py
│   │   └── citations.py
│   └── mcp/
│       ├── __init__.py
│       ├── server.py
│       └── tools.py
├── tests/
│   ├── conftest.py
│   ├── test_config.py
│   ├── test_markdown_parser.py
│   ├── test_docstring_parser.py
│   ├── test_pdf_parser.py
│   ├── test_chunker.py
│   ├── test_references.py
│   ├── test_entity_extractor.py
│   ├── test_vector_store.py
│   ├── test_graph_store.py
│   ├── test_registry.py
│   ├── test_hybrid_retrieval.py
│   ├── test_citations.py
│   └── test_mcp_tools.py
├── docs/
│   └── sample.md
└── memory/                 ← auto-created, gitignored
    ├── chroma/
    ├── graph.json
    └── registry.db
```

---

## Alternatives Considered

### Context7 (rejected)
- Hosted service for library docs only, not local docs
- Already integrates with OpenCode but doesn't cover the local docs use case

### LightRAG only (rejected)
- No doc-structure awareness (treats everything as unstructured text)
- No cross-reference graph (markdown links ignored)
- No native MCP server (REST API only)
- No granular source citations

### LlamaIndex (rejected)
- Framework, not a turnkey solution — more code to write
- No built-in cross-reference extraction

### Microsoft GraphRAG (rejected)
- Heavy LLM-based community detection (expensive indexing)
- No native MCP server
- Less suited for documentation specifically

---

## Next Steps (if needed)
- Install `reportlab` to enable the PDF parser test: `pip install reportlab`
- Install Ollama and pull a model for real entity extraction: `ollama pull llama3.1`
- Add more sources to `config.yaml: sources.local`
- Consider adding `tree-sitter` for C# docstring extraction if needed

# Session Summary

## Goal
- Build a custom graph-based RAG documentation memory system with hybrid vector+graph retrieval, structure-aware chunking, cross-reference extraction, LLM-based entity extraction, an MCP server (stdio + HTTP/SSE) for LLM clients to search local project docs, and a human-authored annotation system with rebuild reconciliation.

## Constraints & Preferences
- All project files in `C:\Devel\genai\graph-rag\`
- Python package is `graph_rag/` at repo root (was `src/graph_rag/` → `src/` → `graph_rag/`)
- Memory storage (chroma, graph.json, registry.db, annotations.json) in configurable `memory_dir` with fallback to `<project_dir>/memory/`
- Path C chosen (full custom build, not LightRAG or off-the-shelf)
- Pluggable LLM provider via litellm (config-driven: ollama/openai/azure/anthropic/openrouter)
- Pluggable embedding provider: local sentence-transformers (default) or remote via litellm (openai/azure/cohere)
- ChromaDB for vectors, NetworkX+JSON for graph, SQLite for registry, JSON for annotations
- Retrieval-only (no generation/answer composition)
- Doc formats: Markdown, plain text, PDF, Python docstrings
- MCP server: both stdio and HTTP/SSE transports; single entry point via `graph_rag.cli serve`
- Layered config: built-in defaults → user-level → repo-level → explicit (`--config` or `GRAPH_RAG_CONFIG`) → env vars → CLI args
- Entity extraction can be disabled or fail gracefully via `ExtractionConfig`
- Tests must use AAA pattern with `#region Arrange/Act/Assert` blocks (per AGENTS.md)
- Python 3.12.10, venv at `.venv`
- No logging in the project (only typer.echo/print)
- Annotations: Graph + Vector (embedded/searchable), separate `annotations.json` persistence, both explicit entity names and LLM auto-resolution (fallback), rebuild reconciliation via Option B (CLI non-interactive report, MCP agent-driven resolution)

## Progress
### Done
- Phase 1: Scaffold — `pyproject.toml`, `.gitignore`, `.env.example`, `config.yaml`, `config.example.yaml`, `README.md`, `__init__.py` files, venv created, dependencies installed
- Phase 2: Parsers — `parser.py` (format dispatcher), `markdown_parser.py`, `text_parser.py`, `pdf_parser.py` (pypdf), `docstring_parser.py` (ast-based for .py)
- Phase 3: Chunker — `chunker.py` with `StructureAwareChunker`: heading-aware splitting, `heading_path` preservation, `line_start/line_end` tracking, outbound link extraction
- Phase 4: Stores — `vector_store.py` (ChromaDB wrapper with embedding backend abstraction), `graph_store.py` (NetworkX MultiDiGraph with JSON persistence), `registry.py` (SQLite for sources/documents)
- Phase 5: References + entity extractor — `references.py`, `entity_extractor.py` (litellm-based, mockable via `llm_callable`)
- Phase 6: Retrieval — `hybrid.py`, `reranker.py` (BM25), `citations.py`
- Phase 7: MCP server — `server.py` (FastMCP with 12 tools, `create_server()`, `run_stdio()`, `run_http()`), `tools.py` (`ToolContext` + 12 tool functions), `cli.py` (typer CLI: ingest/rebuild/serve/search/stats/list-sources/list-docs/reconcile)
- Phase 8: Tests — 152 passed, 1 skipped (PDF test needs `reportlab`)
- Layered config: `get_user_config_dir()`, `find_config_files()`, `_deep_merge()`, updated `load_config(config_path)`; env vars `MEMORY_DIR`, `EMBEDDING_MODEL`, `EMBEDDING_PROVIDER`, `EMBEDDING_API_KEY`, `EMBEDDING_BASE_URL`, `LITELLM_*`, `GRAPH_RAG_CONFIG`
- `ExtractionConfig` added (`enabled: bool`, `fail_gracefully: bool`); `_ingest_path` wraps entity extraction in try/except
- Embedding provider support: `EmbeddingBackend` protocol, `LocalEmbeddingBackend`, `LiteLLMEmbeddingBackend`, `create_embedding_backend()` factory; `VectorStore` accepts full embedding config or injected backend
- `server.run_streamable_http_async()` bug fixed → `server.run(transport="streamable-http")`
- MCP server consolidated to single entry point: `graph_rag.cli serve` (removed `main()`, `_parse_args()`, `__main__` block from `server.py`)
- `rdnet-manual` instance: `config.yaml` + `WALKTHROUGH.md` created at `C:\Devel\genai\rdnet-manual\`
- OpenCode remote MCP connection requires `/mcp` suffix in URL (e.g. `http://127.0.0.1:8766/mcp`)
- Annotation system implementation:
  - `models.py` — Added `Annotation` dataclass (`annotation_id`, `text`, `about`, `author`, `target_entities`, `extracted_entities`, `extracted_relations`, `created_at`, `status`), `to_dict()`/`from_dict()` serialization
  - `config.py` — Added `annotations_path` to `StorageConfig`, new `AnnotationConfig` with `relink_threshold: float = 0.85`, added to `AppConfig`
  - `store/annotation_store.py` — NEW: `AnnotationStore` (JSON-backed, CRUD: add/get/list_all/get_by_entity/update_status/update_target_entities/delete/count, `now_iso()`)
  - `store/graph_store.py` — Added `add_annotation_node()`, `link_annotation_to_entity()`, `get_annotations_for_entity()`, `remove_annotation_node()`, `annotation_count()`, `get_all_entity_names()`
  - `store/vector_store.py` — Added `add_annotation()` (embeds+stores with `type: "annotation"` metadata), `delete_annotation()`, added `type` + `annotation_id` fields to query results
  - `ingest/annotator.py` — NEW: `Annotator` class with `interpret()` method, `_parse_annotation_response()`, `ANNOTATION_PROMPT`/`ANNOTATION_SYSTEM`, mockable via `llm_callable`, fast path with `explicit_targets`
  - `ingest/reconciler.py` — NEW: `AnnotationReconciler` with `reconcile()`, `_fuzzy_match()` (difflib.SequenceMatcher), `ReconciliationReport`/`StaleDetail` dataclasses; auto-relinks ≥0.85 confidence, flags <0.85 as stale, no candidates as orphaned
  - `mcp/tools.py` — Added `annotation_store`, `annotator`, `reconciler` properties to `ToolContext`; added 4 tools (`add_annotation`, `list_annotations`, `get_annotations`, `resolve_annotation`); modified `rebuild()` to call `_reconcile_annotations()` and include reconciliation report; updated `graph_stats()` with annotation counts; all 12 tools in `TOOL_REGISTRY`
  - `mcp/server.py` — Registered 4 annotation tools on FastMCP server, updated instructions string (12 tools)
  - `cli.py` — Added `reconcile` command (interactive terminal prompts: relink/keep_orphaned/delete/skip)
- Annotation tests:
  - `test_annotation_store.py` — 12 tests, all PASSED
  - `test_annotator.py` — 9 tests (parse + annotator), all PASSED
  - `test_reconciler.py` — 7 tests, all PASSED (after fixing stale/orphaned logic and test data)
  - `test_mcp_tools.py` — Added ~12 annotation tool tests (add with explicit entities, add with LLM resolution, list, list with status filter, get by entity, resolve delete/relink/keep_orphaned, annotation in vector search, graph_stats includes annotations, rebuild includes reconciliation)

### In Progress
- (none)

### Blocked
- (none)

## Key Decisions
- Package renamed `src/` → `graph_rag/` to give proper import name (`from graph_rag.config import ...`)
- MCP server consolidated to `graph_rag.cli serve` only; removed `graph_rag.mcp.server` as entry point (was redundant with CLI)
- `--config` flag uses Typer global callback (`_State.config_path`); `GRAPH_RAG_CONFIG` env var as alternative
- Deep merge: nested dicts merged recursively, lists (e.g. `sources.local`) replaced entirely
- `get_user_config_dir()`: XDG_CONFIG_HOME checked first (even on Windows), then APPDATA, then `~/.config/graph-rag`
- Entity extraction fails gracefully by default (`fail_gracefully: true`) — vector search works without LLM
- litellm used only for entity extraction (`litellm.completion()`) and optional remote embeddings (`litellm.embedding()`)
- OpenRouter config: `provider: openrouter`, `model: z-ai/glm-5.2`, `base_url: null` (litellm auto-detects `https://openrouter.ai/api/v1`)
- Annotations stored in separate `annotations.json` (NOT cleared by rebuild); graph links recreated during reconciliation
- Annotation vector entries use `ann_` prefix in ChromaDB IDs and `metadata.type: "annotation"` to distinguish from chunks
- Rebuild reconciliation uses Option B: CLI `rebuild` non-interactive (auto-relink + report), MCP `rebuild` returns stale_details for agent-driven resolution via `resolve_annotation()` tool
- Fuzzy matching uses `difflib.SequenceMatcher` (no LLM call, deterministic); threshold 0.85 for auto-relink
- Reconciler logic: auto-relink only if `len(auto_relinked) >= len(missing)`; stale if some valid/suggestions remain; orphaned if no candidates at all
- LAN access requires `host: 0.0.0.0` in config + Windows firewall rule for port 8766 (user declined to change for now)

## Next Steps
- Update `config.example.yaml` with `annotations_path` and `annotations.relink_threshold`
- Update `WALKTHROUGH.md` to document annotation tools and `/mcp` suffix
- (Optional) Add Python logging throughout the project
- (Optional) Install `reportlab` to enable skipped PDF test
- (Optional) Optimize `_ingest_path` double-chunking (calls `self.chunker.chunk(doc)` twice)

## Critical Context
- 152 tests collected (was 112 before annotations); all pass except 1 skipped PDF test
- `pyproject.toml`: `packages = ["graph_rag"]`, entry point `graph-rag = "graph_rag.cli:app"`, `pythonpath = ["graph_rag"]`
- All imports use `graph_rag.X` (not `src.X`)
- ChromaDB holds file locks on Windows — `VectorStore.close()` calls `self._client.reset()`; `tmp_dir` fixture retries with `gc.collect()`
- `sentence-transformers` warns about unauthenticated HF Hub requests — cosmetic only
- MCP streamable-http transport mounts at `/mcp` path, not root `/`
- FastMCP `.run(transport="streamable-http")` is synchronous; `.run_streamable_http_async()` is async coroutine (must not be called without await)
- `config.yaml` in `rdnet-manual` uses port 8766, `memory_dir: ./memory`, glob `*.pdf`, `extraction.fail_gracefully: true`
- Agent stdio config: `["-m", "graph_rag.cli", "serve", "--config", "C:/path/to/config.yaml"]`
- Agent remote config: `{"type": "remote", "url": "http://127.0.0.1:8766/mcp", "enabled": true}`
- LAN access requires `host: 0.0.0.0` in config.yaml + firewall rule `New-NetFirewallRule -DisplayName "graph-rag MCP" -Direction Inbound -Protocol TCP -LocalPort 8766 -Action Allow`
- Reconciler test fix: entity names used in tests must be sufficiently different to avoid false fuzzy matches (e.g. "ServerA" vs "ServerB" → ratio >0.85; use "QuantumReactor" instead)
- Annotation LLM prompt includes existing entity list to help target resolution
- `Annotation.create()` uses `_hash_id(text, about, author, created_at)` for stable IDs

## Relevant Files
- `C:\Devel\genai\graph-rag\pyproject.toml` — project config, `packages = ["graph_rag"]`, entry point `graph_rag.cli:app`
- `C:\Devel\genai\graph-rag\config.yaml` — runtime config (LLM, embedding, storage, chunking, retrieval, extraction, annotations, MCP, sources)
- `C:\Devel\genai\graph-rag\config.example.yaml` — template with all options + layering docs (needs annotation config added)
- `C:\Devel\genai\graph-rag\graph_rag\config.py` — `load_config()`, `resolve_memory_dir()`, `get_user_config_dir()`, `find_config_files()`, `_deep_merge()`, `ExtractionConfig`, `AnnotationConfig` (`relink_threshold: 0.85`), `StorageConfig` (with `annotations_path`), `EmbeddingConfig`
- `C:\Devel\genai\graph-rag\graph_rag\models.py` — `DocNode`, `Chunk`, `Entity`, `Relation`, `SearchResult`, `Annotation` dataclasses; `Annotation.to_dict()`/`from_dict()`
- `C:\Devel\genai\graph-rag\graph_rag\ingest\parser.py` — format detection + dispatch
- `C:\Devel\genai\graph-rag\graph_rag\ingest\chunker.py` — `StructureAwareChunker`
- `C:\Devel\genai\graph-rag\graph_rag\ingest\references.py` — `ReferenceExtractor`
- `C:\Devel\genai\graph-rag\graph_rag\ingest\entity_extractor.py` — `EntityExtractor` with `llm_callable` injection
- `C:\Devel\genai\graph-rag\graph_rag\ingest\annotator.py` — NEW: `Annotator` class, `_parse_annotation_response()`, `ANNOTATION_PROMPT`, `ANNOTATION_SYSTEM`
- `C:\Devel\genai\graph-rag\graph_rag\ingest\reconciler.py` — NEW: `AnnotationReconciler`, `_fuzzy_match()`, `ReconciliationReport`, `StaleDetail`
- `C:\Devel\genai\graph-rag\graph_rag\store\vector_store.py` — `VectorStore`, `EmbeddingBackend` protocol, `LocalEmbeddingBackend`, `LiteLLMEmbeddingBackend`, `create_embedding_backend()`, `add_annotation()`, `delete_annotation()`, `type` field in query results
- `C:\Devel\genai\graph-rag\graph_rag\store\graph_store.py` — `GraphStore` NetworkX + JSON; annotation methods: `add_annotation_node()`, `link_annotation_to_entity()`, `get_annotations_for_entity()`, `remove_annotation_node()`, `annotation_count()`, `get_all_entity_names()`
- `C:\Devel\genai\graph-rag\graph_rag\store\annotation_store.py` — NEW: `AnnotationStore` JSON-backed CRUD
- `C:\Devel\genai\graph-rag\graph_rag\store\registry.py` — `Registry` SQLite
- `C:\Devel\genai\graph-rag\graph_rag\retrieval\hybrid.py` — `HybridRetriever`
- `C:\Devel\genai\graph-rag\graph_rag\retrieval\reranker.py` — BM25 reranking
- `C:\Devel\genai\graph-rag\graph_rag\retrieval\citations.py` — `build_citation()` + `to_search_result()`
- `C:\Devel\genai\graph-rag\graph_rag\mcp\server.py` — `create_server()` with 12 registered tools, `run_stdio()`, `run_http()`
- `C:\Devel\genai\graph-rag\graph_rag\mcp\tools.py` — `ToolContext` with `annotation_store`/`annotator`/`reconciler` properties, `_reconcile_annotations()` helper; 12 tool functions; `TOOL_REGISTRY` with all 12 tools; `rebuild()` includes reconciliation report
- `C:\Devel\genai\graph-rag\graph_rag\cli.py` — typer CLI; commands: ingest/rebuild/serve/search/stats/list-sources/list-docs/reconcile
- `C:\Devel\genai\graph-rag\tests\conftest.py` — fixtures: `tmp_dir`, `vector_store`, `graph_store`, `registry`, `chunker`, `entity_extractor`, `sample_doc`, `sample_chunks`, `SAMPLE_MARKDOWN`, `SAMPLE_PYTHON`, `mock_llm_callable`
- `C:\Devel\genai\graph-rag\tests\test_annotation_store.py` — NEW: 12 tests for AnnotationStore CRUD + persistence
- `C:\Devel\genai\graph-rag\tests\test_annotator.py` — NEW: 9 tests for `_parse_annotation_response()` + `Annotator.interpret()`
- `C:\Devel\genai\graph-rag\tests\test_reconciler.py` — NEW: 7 tests for `AnnotationReconciler` (valid, auto-relink, stale, orphaned, partial, empty, mixed)
- `C:\Devel\genai\graph-rag\tests\test_mcp_tools.py` — Updated: original 10 tests + ~12 new annotation tool tests (add, list, get, resolve, vector search, graph_stats, rebuild reconciliation)
- `C:\Devel\genai\graph-rag\tests\test_config.py` — 23 tests: resolve_memory_dir, deep_merge, get_user_config_dir, find_config_files, layered load_config
- `C:\Devel\genai\graph-rag\tests\test_vector_store.py` — 14 tests: VectorStore, embedding backend factory, local/litellm backends, mock backend injection
- `C:\Devel\genai\rdnet-manual\config.yaml` — instance config (port 8766, PDF glob, memory_dir ./memory)
- `C:\Devel\genai\rdnet-manual\WALKTHROUGH.md` — complete setup guide for RDNet PDF instance
- `C:\Devel\genai\rdnet-manual\RDNet 4 USER MANUAL EN.pdf` — 8.5MB PDF source document

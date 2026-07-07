# graph-rag

Graph-based RAG documentation memory with hybrid retrieval and an MCP server interface.

## What it does

Indexes local documentation (markdown, plain text, PDF, Python docstrings) into a
hybrid vector + graph store so an LLM client can search them with structure-aware
context retrieval and precise citations.

## Quick start

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -e ".[dev]"

# Ingest local docs
graph-rag ingest --source project-docs

# Start MCP server (stdio + HTTP on 127.0.0.1:8765)
graph-rag serve
```

## Memory storage

The memory store (vector DB, graph, source registry) lives at the path configured
in `config.yaml: storage.memory_dir`. When that is `null`, it falls back to
`<project_dir>/memory/`. Override via the `MEMORY_DIR` environment variable.

## Configuration

See `config.yaml` for all options (LLM provider, embedding model, chunking,
retrieval, MCP transport, sources).

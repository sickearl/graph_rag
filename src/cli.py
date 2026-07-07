"""CLI for graph-rag: ingest, rebuild, serve, and search.

Usage:
    graph-rag ingest --source project-docs
    graph-rag rebuild --source project-docs
    graph-rag serve [--http]
    graph-rag search "query text"
    graph-rag stats
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import typer

from src.config import load_config

app = typer.Typer(help="graph-rag: documentation memory CLI")


@app.command()
def ingest(
    source: str = typer.Option(..., help="Source name to ingest (must be in config.yaml)"),
    path: Optional[str] = typer.Option(None, help="Override source path"),
) -> None:
    """Ingest documents from a registered source."""
    from src.mcp.tools import ToolContext

    config, project_dir, memory_dir = load_config()
    ctx = ToolContext(config, project_dir, memory_dir)

    sources = {s.name: s for s in config.sources.local}
    if source not in sources:
        typer.echo(f"Source '{source}' not found. Configured sources: {list(sources)}")
        raise typer.Exit(1)

    src = sources[source]
    src_path = path or src.path
    glob_pattern = src.glob

    ctx.registry.register_source(source, src_path, glob_pattern, source_type="local")
    result = ctx._ingest_path(src_path, source, glob_pattern)
    typer.echo(json.dumps(result, indent=2, ensure_ascii=False))


@app.command()
def rebuild(
    source: Optional[str] = typer.Option(None, help="Source to rebuild, or all if omitted"),
) -> None:
    """Clear and reingest documents."""
    from src.mcp.tools import ToolContext, rebuild as rebuild_fn

    config, project_dir, memory_dir = load_config()
    ctx = ToolContext(config, project_dir, memory_dir)
    result = rebuild_fn(ctx, source)
    typer.echo(json.dumps(result, indent=2, ensure_ascii=False))


@app.command()
def serve(
    http: bool = typer.Option(False, "--http", help="Start HTTP server instead of stdio"),
) -> None:
    """Start the MCP server (stdio by default, or HTTP with --http)."""
    from src.mcp.server import run_http, run_stdio

    if http:
        config, _, _ = load_config()
        typer.echo(f"Starting MCP HTTP server on {config.mcp.http.host}:{config.mcp.http.port}...")
        run_http(config.mcp.http.host, config.mcp.http.port)
    else:
        typer.echo("Starting MCP stdio server...")
        run_stdio()


@app.command()
def search(
    query: str = typer.Argument(..., help="Search query"),
    top_k: int = typer.Option(5, help="Number of results"),
    mode: str = typer.Option("hybrid", help="Search mode: hybrid|vector|graph"),
) -> None:
    """Search the documentation memory."""
    from src.mcp.tools import ToolContext, search_docs

    config, project_dir, memory_dir = load_config()
    ctx = ToolContext(config, project_dir, memory_dir)
    result = search_docs(ctx, query, top_k, mode)
    typer.echo(json.dumps(result, indent=2, ensure_ascii=False))


@app.command()
def stats() -> None:
    """Show graph and vector store statistics."""
    from src.mcp.tools import ToolContext, graph_stats

    config, project_dir, memory_dir = load_config()
    ctx = ToolContext(config, project_dir, memory_dir)
    result = graph_stats(ctx)
    typer.echo(json.dumps(result, indent=2, ensure_ascii=False))


@app.command()
def list_sources() -> None:
    """List all registered sources."""
    from src.mcp.tools import ToolContext, list_sources as ls_fn

    config, project_dir, memory_dir = load_config()
    ctx = ToolContext(config, project_dir, memory_dir)
    result = ls_fn(ctx)
    typer.echo(json.dumps(result, indent=2, ensure_ascii=False))


@app.command()
def list_docs(
    source: Optional[str] = typer.Option(None, help="Filter by source name"),
) -> None:
    """List all ingested documents."""
    from src.mcp.tools import ToolContext, list_docs as ld_fn

    config, project_dir, memory_dir = load_config()
    ctx = ToolContext(config, project_dir, memory_dir)
    result = ld_fn(ctx, source)
    typer.echo(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    app()

"""CLI for graph-rag: ingest, rebuild, serve, and search.

Usage:
    graph-rag [--config <path>]                        # stdio server (default)
    graph-rag [--config <path>] serve                  # HTTP server
    graph-rag [--config <path>] ingest --source project-docs
    graph-rag [--config <path>] rebuild --source project-docs
    graph-rag [--config <path>] search "query text"
    graph-rag [--config <path>] stats
"""

from __future__ import annotations

import json
from typing import Optional

import typer
from typer.core import TyperGroup

from graph_rag.config import load_config


class _State:
    """Holds the global --config option value."""

    config_path: Optional[str] = None


def _config_callback(ctx: typer.Context, param: typer.CallbackParam, value: Optional[str]):
    """Store the --config option in the Typer context state."""
    _State.config_path = value
    return value


app = typer.Typer(help="graph-rag: documentation memory CLI", invoke_without_command=True)


@app.callback()
def main_callback(
    ctx: typer.Context,
    config: Optional[str] = typer.Option(
        None,
        "--config", "-c",
        help="Path to config file (replaces repo-level config.yaml). Also accepts $GRAPH_RAG_CONFIG.",
        callback=_config_callback,
        is_eager=True,
    ),
) -> None:
    """graph-rag: documentation memory CLI with optional --config override.

    With no subcommand, starts the MCP stdio server. Use `serve` to start
    the HTTP server instead.
    """
    if ctx.invoked_subcommand is None:
        from graph_rag.mcp.server import run_stdio

        typer.echo("Starting MCP stdio server...")
        run_stdio(_State.config_path)


def _load():
    """Load config using the global --config path if set."""
    return load_config(_State.config_path)


@app.command()
def ingest(
    source: str = typer.Option(..., help="Source name to ingest (must be in config)"),
    path: Optional[str] = typer.Option(None, help="Override source path"),
) -> None:
    """Ingest documents from a registered source."""
    from graph_rag.mcp.tools import ToolContext

    config, project_dir, memory_dir = _load()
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
    from graph_rag.mcp.tools import ToolContext, rebuild as rebuild_fn

    config, project_dir, memory_dir = _load()
    ctx = ToolContext(config, project_dir, memory_dir)
    result = rebuild_fn(ctx, source)
    typer.echo(json.dumps(result, indent=2, ensure_ascii=False))


@app.command()
def serve() -> None:
    """Start the MCP HTTP server."""
    from graph_rag.mcp.server import run_http

    config, _, _ = _load()
    typer.echo(f"Starting MCP HTTP server on {config.mcp.http.host}:{config.mcp.http.port}...")
    run_http(config.mcp.http.host, config.mcp.http.port, _State.config_path)


@app.command()
def search(
    query: str = typer.Argument(..., help="Search query"),
    top_k: int = typer.Option(5, help="Number of results"),
    mode: str = typer.Option("hybrid", help="Search mode: hybrid|vector|graph"),
) -> None:
    """Search the documentation memory."""
    from graph_rag.mcp.tools import ToolContext, search_docs

    config, project_dir, memory_dir = _load()
    ctx = ToolContext(config, project_dir, memory_dir)
    result = search_docs(ctx, query, top_k, mode)
    typer.echo(json.dumps(result, indent=2, ensure_ascii=False))


@app.command()
def stats() -> None:
    """Show graph and vector store statistics."""
    from graph_rag.mcp.tools import ToolContext, graph_stats

    config, project_dir, memory_dir = _load()
    ctx = ToolContext(config, project_dir, memory_dir)
    result = graph_stats(ctx)
    typer.echo(json.dumps(result, indent=2, ensure_ascii=False))


@app.command()
def list_sources() -> None:
    """List all registered sources."""
    from graph_rag.mcp.tools import ToolContext, list_sources as ls_fn

    config, project_dir, memory_dir = _load()
    ctx = ToolContext(config, project_dir, memory_dir)
    result = ls_fn(ctx)
    typer.echo(json.dumps(result, indent=2, ensure_ascii=False))


@app.command()
def list_docs(
    source: Optional[str] = typer.Option(None, help="Filter by source name"),
) -> None:
    """List all ingested documents."""
    from graph_rag.mcp.tools import ToolContext, list_docs as ld_fn

    config, project_dir, memory_dir = _load()
    ctx = ToolContext(config, project_dir, memory_dir)
    result = ld_fn(ctx, source)
    typer.echo(json.dumps(result, indent=2, ensure_ascii=False))


@app.command()
def reconcile() -> None:
    """Interactively resolve stale annotations after a rebuild.

    Checks all annotations with status 'stale' or 'orphaned' and prompts
    for each: relink to a suggested entity, keep orphaned, or delete.
    """
    from graph_rag.mcp.tools import ToolContext, resolve_annotation as resolve_fn
    from graph_rag.ingest.reconciler import AnnotationReconciler

    config, project_dir, memory_dir = _load()
    ctx = ToolContext(config, project_dir, memory_dir)

    report = ctx._reconcile_annotations()

    stale = report.get("stale_details", [])
    if not stale:
        typer.echo("No stale annotations to reconcile.")
        return

    typer.echo(f"\nFound {len(stale)} stale annotation(s):\n")

    for i, detail in enumerate(stale, 1):
        ann_id = detail["annotation_id"]
        typer.echo(f"[{i}/{len(stale)}] \"{detail['text']}\"")
        typer.echo(f"  About: {detail['about']}")
        typer.echo(f"  Missing entities: {', '.join(detail['missing_entities'])}")

        suggestions = detail.get("suggested_matches", [])
        if suggestions:
            for s in suggestions:
                if s.get("suggested"):
                    typer.echo(
                        f"  Suggested: \"{s['suggested']}\" "
                        f"(confidence: {s['confidence']})"
                    )
                else:
                    typer.echo("  No suggested match found.")

        typer.echo()
        typer.echo("  [r]elink  [k]eep orphaned  [d]elete  [s]kip")
        choice = typer.prompt("  Choice", default="s", show_default=True)
        choice = choice.strip().lower()

        if choice == "r":
            suggested_name = None
            for s in suggestions:
                if s.get("suggested"):
                    suggested_name = s["suggested"]
                    break

            if suggested_name:
                entity_name = typer.prompt(
                    "  Relink to entity", default=suggested_name
                )
            else:
                entity_name = typer.prompt("  Relink to entity")

            result = resolve_fn(ctx, ann_id, "relink", [entity_name])
            typer.echo(f"  → {result.get('status', 'done')}\n")
        elif choice == "d":
            result = resolve_fn(ctx, ann_id, "delete")
            typer.echo(f"  → {result.get('status', 'done')}\n")
        elif choice == "k":
            result = resolve_fn(ctx, ann_id, "keep_orphaned")
            typer.echo(f"  → {result.get('status', 'done')}\n")
        else:
            typer.echo("  → skipped\n")


@app.command()
def retry_extraction(
    source: Optional[str] = typer.Option(None, help="Filter by source name"),
) -> None:
    """Retry entity extraction for chunks that failed in a previous ingestion."""
    from graph_rag.mcp.tools import ToolContext, retry_extraction as retry_fn

    config, project_dir, memory_dir = _load()
    ctx = ToolContext(config, project_dir, memory_dir)
    result = retry_fn(ctx, source)
    typer.echo(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    app()

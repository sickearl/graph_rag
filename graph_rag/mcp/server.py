"""MCP server for graph-rag documentation memory.

Exposes 8 tools via the Model Context Protocol. Supports both stdio
and HTTP/SSE transports.

Usage:
    # stdio (default, for agents)
    python -m graph_rag.mcp.server [--config <path>]

    # HTTP/SSE
    python -m graph_rag.mcp.server --http [--config <path>]
"""

from __future__ import annotations

import json
import sys
from typing import Optional

from mcp.server.fastmcp import FastMCP

from graph_rag.config import load_config
from graph_rag.mcp.tools import ToolContext, TOOL_REGISTRY


def create_server(config_path: Optional[str] = None) -> tuple[FastMCP, ToolContext]:
    """Create and configure the MCP server with all tools.

    Args:
        config_path: Optional explicit path to config file. If None,
            auto-discovers via layered config resolution.

    Returns:
        Tuple of (server, tool_context).
    """
    config, project_dir, memory_dir = load_config(config_path)
    ctx = ToolContext(config, project_dir, memory_dir)

    server = FastMCP(
        "graph-rag",
        instructions=(
            "Graph-based RAG documentation memory. "
            "Use search_docs to find relevant documentation chunks with citations. "
            "Use add_doc to ingest local files, fetch_doc for web URLs, "
            "list_sources/list_docs to browse the corpus, graph_stats for "
            "store statistics, and rebuild to reingest."
        ),
    )

    @server.tool()
    def search_docs(query: str, top_k: int = 5, mode: str = "hybrid") -> str:
        """Search the documentation memory for relevant chunks.

        Args:
            query: Natural language search query.
            top_k: Maximum number of results (default 5).
            mode: "hybrid" (vector+graph), "vector", or "graph".

        Returns:
            JSON string with ranked results, citations, and related chunks.
        """
        result = TOOL_REGISTRY["search_docs"](ctx, query, top_k, mode)
        return json.dumps(result, ensure_ascii=False, indent=2)

    @server.tool()
    def get_doc(source_path: str) -> str:
        """Get the full content and metadata of a document by its path.

        Args:
            source_path: Path to the document file.

        Returns:
            JSON string with document content and metadata.
        """
        result = TOOL_REGISTRY["get_doc"](ctx, source_path)
        return json.dumps(result, ensure_ascii=False, indent=2)

    @server.tool()
    def add_doc(path: str, source_name: str = "ad-hoc", recursive: bool = True) -> str:
        """Ingest a local file or directory into the documentation memory.

        Args:
            path: Path to file or directory to ingest.
            source_name: Name to register this under (default "ad-hoc").
            recursive: If directory, recurse into subdirectories (default True).

        Returns:
            JSON string with ingestion summary.
        """
        result = TOOL_REGISTRY["add_doc"](ctx, path, source_name, recursive)
        return json.dumps(result, ensure_ascii=False, indent=2)

    @server.tool()
    def fetch_doc(url: str, source_name: str = "web") -> str:
        """Fetch an external URL, parse its content, and ingest it.

        Args:
            url: URL to fetch and ingest.
            source_name: Source name for the registry (default "web").

        Returns:
            JSON string with ingestion summary.
        """
        result = TOOL_REGISTRY["fetch_doc"](ctx, url, source_name)
        return json.dumps(result, ensure_ascii=False, indent=2)

    @server.tool()
    def list_sources() -> str:
        """List all registered documentation sources.

        Returns:
            JSON string with source list and ingestion timestamps.
        """
        result = TOOL_REGISTRY["list_sources"](ctx)
        return json.dumps(result, ensure_ascii=False, indent=2)

    @server.tool()
    def list_docs(source: str = "") -> str:
        """List all ingested documents, optionally filtered by source.

        Args:
            source: Optional source name to filter by. Empty for all.

        Returns:
            JSON string with document list.
        """
        src = source if source else None
        result = TOOL_REGISTRY["list_docs"](ctx, src)
        return json.dumps(result, ensure_ascii=False, indent=2)

    @server.tool()
    def graph_stats() -> str:
        """Get statistics about the graph and vector stores.

        Returns:
            JSON string with node, edge, entity, and chunk counts.
        """
        result = TOOL_REGISTRY["graph_stats"](ctx)
        return json.dumps(result, ensure_ascii=False, indent=2)

    @server.tool()
    def rebuild(source: str = "") -> str:
        """Clear and reingest documents from registered sources.

        Args:
            source: Optional source name to rebuild. Empty for all sources.

        Returns:
            JSON string with rebuild summary.
        """
        src = source if source else None
        result = TOOL_REGISTRY["rebuild"](ctx, src)
        return json.dumps(result, ensure_ascii=False, indent=2)

    return server, ctx


def run_stdio(config_path: Optional[str] = None) -> None:
    """Run the MCP server in stdio mode."""
    server, _ = create_server(config_path)
    server.run()


def run_http(host: str = "127.0.0.1", port: int = 8765, config_path: Optional[str] = None) -> None:
    """Run the MCP server in HTTP/SSE mode."""
    server, _ = create_server(config_path)
    server.settings.host = host
    server.settings.port = port
    server.run(transport="streamable-http")


def _parse_args(argv: list[str]) -> tuple[bool, Optional[str]]:
    """Parse --http and --config from argv.

    Returns:
        Tuple of (use_http, config_path).
    """
    use_http = False
    config_path: Optional[str] = None

    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--http":
            use_http = True
        elif arg in ("--config", "-c"):
            if i + 1 < len(argv):
                config_path = argv[i + 1]
                i += 1
        elif arg.startswith("--config="):
            config_path = arg.split("=", 1)[1]
        i += 1

    return use_http, config_path


def main() -> None:
    """Main entrypoint: starts the MCP server based on CLI args.

    Supports:
        --http          Start HTTP/SSE server instead of stdio
        --config <path> Use this config file (replaces repo-level config.yaml)
    """
    use_http, config_path = _parse_args(sys.argv[1:])

    if use_http:
        config, _, _ = load_config(config_path)
        host = config.mcp.http.host
        port = config.mcp.http.port
        run_http(host, port, config_path)
    else:
        run_stdio(config_path)


if __name__ == "__main__":
    main()

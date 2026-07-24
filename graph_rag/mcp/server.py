"""MCP server for graph-rag documentation memory.

Exposes 12 tools via the Model Context Protocol. Supports both stdio
and HTTP/SSE transports.

Server is started via the CLI:
    # stdio (default, for local agents)
    graph-rag [--config <path>]

    # HTTP/SSE
    graph-rag serve [--config <path>]
"""

from __future__ import annotations

import json
from typing import Optional

from mcp.server.fastmcp import FastMCP

from graph_rag.config import load_config
from graph_rag.mcp.tools import ToolContext, TOOL_REGISTRY


DEFAULT_INSTRUCTIONS = (
    "Graph-based RAG documentation memory. "
    "Use search_docs to find relevant documentation chunks with citations. "
    "Use add_doc to ingest local files, fetch_doc for web URLs, "
    "list_sources/list_docs to browse the corpus, graph_stats for "
    "store statistics, and rebuild to reingest. "
    "Use add_annotation to attach human-authored notes to entities, "
    "list_annotations/get_annotations to browse them, and "
    "resolve_annotation to fix stale links after a rebuild."
)


def _resolve_instructions(server_description: Optional[str]) -> str:
    """Build the MCP instructions string from config.

    - None → use DEFAULT_INSTRUCTIONS
    - "${default}" in the string → replaced with DEFAULT_INSTRUCTIONS
    - otherwise → used as-is
    """
    if server_description is None:
        return DEFAULT_INSTRUCTIONS
    return server_description.replace("${default}", DEFAULT_INSTRUCTIONS)


def create_server(config_path: Optional[str] = None, host: Optional[str] = None) -> tuple[FastMCP, ToolContext]:
    """Create and configure the MCP server with all tools.

    Args:
        config_path: Optional explicit path to config file. If None,
            auto-discovers via layered config resolution.
        host: Optional host override (from run_http). If None, uses
            config.mcp.http.host. Passed to FastMCP constructor so DNS
            rebinding protection is configured correctly for non-localhost.

    Returns:
        Tuple of (server, tool_context).
    """
    config, project_dir, memory_dir = load_config(config_path)
    ctx = ToolContext(config, project_dir, memory_dir)

    server = FastMCP(
        "graph-rag",
        host=host or config.mcp.http.host,
        instructions=_resolve_instructions(config.mcp.server_description),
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

    @server.tool()
    def add_annotation(
        text: str, about: str, entities: str = "", author: str = "user"
    ) -> str:
        """Add a human-authored annotation linked to graph entities.

        Args:
            text: The annotation content.
            about: Context describing what the annotation is about.
            entities: Comma-separated entity names to link directly (optional).
            author: Author identifier (default "user").

        Returns:
            JSON string with annotation details.
        """
        ent_list = (
            [e.strip() for e in entities.split(",") if e.strip()]
            if entities
            else None
        )
        result = TOOL_REGISTRY["add_annotation"](ctx, text, about, ent_list, author)
        return json.dumps(result, ensure_ascii=False, indent=2)

    @server.tool()
    def list_annotations(status: str = "") -> str:
        """List all annotations, optionally filtered by status.

        Args:
            status: Optional filter - "active", "stale", or "orphaned". Empty for all.

        Returns:
            JSON string with annotation list.
        """
        st = status if status else None
        result = TOOL_REGISTRY["list_annotations"](ctx, st)
        return json.dumps(result, ensure_ascii=False, indent=2)

    @server.tool()
    def get_annotations(entity: str) -> str:
        """Get all annotations linked to a specific entity.

        Args:
            entity: Entity name to look up.

        Returns:
            JSON string with matching annotations.
        """
        result = TOOL_REGISTRY["get_annotations"](ctx, entity)
        return json.dumps(result, ensure_ascii=False, indent=2)

    @server.tool()
    def resolve_annotation(
        annotation_id: str, action: str, new_entities: str = ""
    ) -> str:
        """Resolve a stale annotation after rebuild reconciliation.

        Args:
            annotation_id: The annotation to resolve.
            action: "relink", "keep_orphaned", or "delete".
            new_entities: Comma-separated entity names (required for "relink").

        Returns:
            JSON string with resolution result.
        """
        ent_list = (
            [e.strip() for e in new_entities.split(",") if e.strip()]
            if new_entities
            else None
        )
        result = TOOL_REGISTRY["resolve_annotation"](
            ctx, annotation_id, action, ent_list
        )
        return json.dumps(result, ensure_ascii=False, indent=2)

    @server.tool()
    def retry_extraction(source: str = "") -> str:
        """Retry entity extraction for chunks that failed in a previous ingestion.

        Reads the failed-chunks file, reconstructs Chunk objects from the
        graph store, and re-runs entity extraction. Chunks that succeed are
        removed from the failed-chunks file; those that fail again remain.

        Args:
            source: Optional source name to filter. Empty for all sources.

        Returns:
            JSON string with retry summary.
        """
        src = source if source else None
        result = TOOL_REGISTRY["retry_extraction"](ctx, src)
        return json.dumps(result, ensure_ascii=False, indent=2)

    return server, ctx


def run_stdio(config_path: Optional[str] = None) -> None:
    """Run the MCP server in stdio mode."""
    server, _ = create_server(config_path)
    server.run()


def run_http(host: str = "127.0.0.1", port: int = 8765, config_path: Optional[str] = None) -> None:
    """Run the MCP server in HTTP/SSE mode."""
    server, _ = create_server(config_path, host=host)
    server.settings.port = port
    server.run(transport="streamable-http")

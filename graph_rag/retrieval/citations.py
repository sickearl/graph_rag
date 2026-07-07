"""Citation builder: formats chunk metadata into human-readable citations."""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import Any

from graph_rag.models import SearchResult


def build_citation(
    source_path: str,
    heading_path: list[str],
    line_start: int,
    line_end: int,
) -> str:
    """Build a citation string from chunk metadata.

    Format: source_path#heading-path (lines X-Y)

    Examples:
      docs/auth.md > Authentication > OIDC (lines 6-21)
      src/models.py (lines 1-50)
      README.md#installation (lines 15-30)
    """
    parts: list[str] = []

    if source_path:
        parts.append(source_path)

    if heading_path:
        heading_str = " > ".join(heading_path)
        parts.append(f"[{heading_str}]")

    if line_start > 0 or line_end > 0:
        parts.append(f"(lines {line_start}-{line_end})")

    return " ".join(parts) if parts else "(unknown)"


def to_search_result(
    chunk_data: dict[str, Any],
    score: float,
    related: list[str] | None = None,
) -> SearchResult:
    """Convert a chunk dict (from vector store) into a SearchResult."""
    return SearchResult(
        chunk_id=chunk_data["chunk_id"],
        source_path=chunk_data.get("source_path", ""),
        heading_path=chunk_data.get("heading_path", []),
        content=chunk_data.get("content", ""),
        line_start=chunk_data.get("line_start", 0),
        line_end=chunk_data.get("line_end", 0),
        score=score,
        citation=build_citation(
            chunk_data.get("source_path", ""),
            chunk_data.get("heading_path", []),
            chunk_data.get("line_start", 0),
            chunk_data.get("line_end", 0),
        ),
        related=related or [],
    )

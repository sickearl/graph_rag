"""Markdown parser: extracts title, content, and heading hierarchy metadata."""

from __future__ import annotations

from typing import Optional

from markdown_it import MarkdownIt

from graph_rag.models import DocNode


def _extract_title(tokens) -> Optional[str]:
    """Return the first H1 heading text, if present."""
    for i, token in enumerate(tokens):
        if token.type == "heading_open" and token.tag == "h1":
            if i + 1 < len(tokens) and tokens[i + 1].type == "inline":
                return tokens[i + 1].content
    return None


def _count_headings(tokens) -> dict[str, int]:
    """Return a count of headings by level."""
    counts: dict[str, int] = {}
    for token in tokens:
        if token.type == "heading_open":
            counts[token.tag] = counts.get(token.tag, 0) + 1
    return counts


def parse_markdown(source_path: str, content: str) -> DocNode:
    """Parse markdown content into a DocNode.

    Extracts the document title (first H1), counts headings by level,
    and stores the full raw content for structure-aware chunking.

    Args:
        source_path: Path to the markdown file.
        content: Full markdown text.

    Returns:
        DocNode with source_type="markdown".
    """
    md = MarkdownIt("commonmark", {"html": True})
    tokens = md.parse(content)

    title = _extract_title(tokens)
    heading_counts = _count_headings(tokens)

    return DocNode.create(
        source_path=source_path,
        source_type="markdown",
        content=content,
        title=title or _title_from_path(source_path),
        metadata={
            "heading_counts": heading_counts,
            "line_count": content.count("\n") + 1,
            "char_count": len(content),
        },
    )


def _title_from_path(source_path: str) -> str:
    """Derive a title from the file name."""
    from pathlib import Path

    name = Path(source_path).stem
    return name.replace("-", " ").replace("_", " ").title()

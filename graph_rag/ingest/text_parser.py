"""Plain text parser: wraps raw text into a DocNode with minimal metadata."""

from __future__ import annotations

from pathlib import Path

from graph_rag.models import DocNode


def parse_text(source_path: str, content: str) -> DocNode:
    """Parse plain text into a DocNode.

    The title is derived from the file name. No structural metadata
    is extracted — the text is stored as-is for fixed-size chunking.

    Args:
        source_path: Path to the text file.
        content: Full text content.

    Returns:
        DocNode with source_type="text".
    """
    title = Path(source_path).stem.replace("-", " ").replace("_", " ").title()

    return DocNode.create(
        source_path=source_path,
        source_type="text",
        content=content,
        title=title,
        metadata={
            "line_count": content.count("\n") + 1,
            "char_count": len(content),
        },
    )

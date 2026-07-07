"""Format-dispatching parser: detects file type and delegates to the right parser."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from graph_rag.models import DocNode

from .markdown_parser import parse_markdown
from .text_parser import parse_text
from .pdf_parser import parse_pdf
from .docstring_parser import parse_docstrings


def detect_source_type(file_path: Path) -> str:
    """Return the source type based on file extension."""
    suffix = file_path.suffix.lower()
    if suffix == ".md":
        return "markdown"
    if suffix == ".pdf":
        return "pdf"
    if suffix == ".py":
        return "docstring"
    if suffix in (".txt", ".rst", ".log"):
        return "text"
    return "text"


def parse_file(file_path: Path, source_name: str = "") -> Optional[DocNode]:
    """Parse a single file into a DocNode, or None if parsing fails.

    Args:
        file_path: Absolute path to the file to parse.
        source_name: Optional name of the source registry this belongs to.

    Returns:
        DocNode with full content and metadata, or None.
    """
    if not file_path.exists() or not file_path.is_file():
        return None

    source_type = detect_source_type(file_path)
    str_path = str(file_path)

    try:
        if source_type == "markdown":
            return parse_markdown(str_path, file_path.read_text(encoding="utf-8"))
        if source_type == "pdf":
            return parse_pdf(str_path)
        if source_type == "docstring":
            return parse_docstrings(str_path, file_path.read_text(encoding="utf-8"))
        return parse_text(str_path, file_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def parse_files(file_paths: list[Path], source_name: str = "") -> list[DocNode]:
    """Parse multiple files, skipping any that fail."""
    docs: list[DocNode] = []
    for fp in file_paths:
        doc = parse_file(fp, source_name)
        if doc is not None:
            docs.append(doc)
    return docs

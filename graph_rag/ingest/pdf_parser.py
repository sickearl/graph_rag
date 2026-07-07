"""PDF parser: extracts text from PDF files using pypdf."""

from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader

from graph_rag.models import DocNode


def parse_pdf(source_path: str) -> DocNode:
    """Parse a PDF file into a DocNode by extracting all text.

    Text is extracted page by page and concatenated with page separators.
    The title is taken from PDF metadata if available, otherwise derived
    from the file name.

    Args:
        source_path: Path to the PDF file.

    Returns:
        DocNode with source_type="pdf".
    """
    reader = PdfReader(source_path)

    pages: list[str] = []
    for page in reader.pages:
        text = page.extract_text() or ""
        pages.append(text.strip())

    content = "\n\n--- Page Break ---\n\n".join(pages)

    title = None
    if reader.metadata:
        raw_title = reader.metadata.title
        if raw_title and raw_title.strip():
            title = raw_title.strip()

    if not title:
        title = Path(source_path).stem.replace("-", " ").replace("_", " ").title()

    return DocNode.create(
        source_path=source_path,
        source_type="pdf",
        content=content,
        title=title,
        metadata={
            "page_count": len(reader.pages),
            "line_count": content.count("\n") + 1,
            "char_count": len(content),
        },
    )

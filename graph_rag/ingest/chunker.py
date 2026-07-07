"""Structure-aware chunker: splits documents by heading boundaries.

For markdown and docstring documents, chunks are split at heading
boundaries so each chunk belongs to exactly one heading section.
The heading_path (list of headings from root to the current section)
is preserved for citation building.

For plain text and PDF documents, a recursive character-based split
is used as a fallback since there is no heading structure.
"""

from __future__ import annotations

import re
import textwrap
from typing import Optional

from graph_rag.models import Chunk, DocNode


_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)
_MD_LINK_RE = re.compile(r"\[([^\]]*)\]\(([^)]+)\)")


class StructureAwareChunker:
    """Chunks documents by heading boundaries, preserving structure metadata."""

    def __init__(self, max_chunk_tokens: int = 512, overlap_tokens: int = 64):
        self.max_chunk_tokens = max_chunk_tokens
        self.overlap_tokens = overlap_tokens

    def chunk(self, doc: DocNode) -> list[Chunk]:
        """Chunk a DocNode into Chunk objects.

        Dispatches based on source_type:
        - markdown / docstring: heading-aware splitting
        - text / pdf: recursive character splitting
        """
        if doc.source_type in ("markdown", "docstring"):
            return self._chunk_by_headings(doc)
        return self._chunk_recursive(doc)

    def _chunk_by_headings(self, doc: DocNode) -> list[Chunk]:
        """Split content at heading boundaries, tracking heading_path."""
        content = doc.raw_content
        lines = content.split("\n")

        sections = self._extract_sections(lines)
        if not sections:
            return self._chunk_recursive(doc)

        chunks: list[Chunk] = []
        for heading_path, start_line, end_line, section_content in sections:
            if not section_content.strip():
                continue

            sub_chunks = self._split_if_too_long(
                section_content,
                doc,
                heading_path,
                start_line,
            )
            for sub_content, sub_start, sub_end in sub_chunks:
                links = self._extract_links(sub_content)
                chunk = Chunk.create(
                    doc_id=doc.doc_id,
                    source_path=doc.source_path,
                    heading_path=list(heading_path),
                    content=sub_content,
                    line_start=sub_start,
                    line_end=sub_end,
                    links=links,
                )
                chunks.append(chunk)

        return chunks if chunks else self._chunk_recursive(doc)

    def _extract_sections(self, lines: list[str]) -> list[tuple[list[str], int, int, str]]:
        """Walk lines and group content under heading paths.

        Returns list of (heading_path, start_line, end_line, content).
        """
        sections: list[tuple[list[str], int, int, str]] = []
        heading_stack: list[tuple[int, str]] = []
        current_start: Optional[int] = None
        current_lines: list[str] = []

        for idx, line in enumerate(lines):
            match = _HEADING_RE.match(line)
            if match:
                if current_start is not None and current_lines:
                    heading_path = [h[1] for h in heading_stack]
                    sections.append((
                        heading_path,
                        current_start,
                        idx - 1,
                        "\n".join(current_lines),
                    ))

                level = len(match.group(1))
                title = match.group(2).strip()

                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))

                current_start = idx
                current_lines = [line]
            else:
                if current_start is None:
                    current_start = idx
                current_lines.append(line)

        if current_start is not None and current_lines:
            heading_path = [h[1] for h in heading_stack]
            sections.append((
                heading_path,
                current_start,
                len(lines) - 1,
                "\n".join(current_lines),
            ))

        return sections

    def _split_if_too_long(
        self, content: str, doc: DocNode, heading_path: list[str],
        start_line: int,
    ) -> list[tuple[str, int, int]]:
        """If content exceeds max tokens, split it with overlap."""
        approx_tokens = len(content) // 4
        if approx_tokens <= self.max_chunk_tokens:
            return [(content, start_line, start_line + content.count("\n"))]

        lines = content.split("\n")
        result: list[tuple[str, int, int]] = []
        current_lines: list[str] = []
        current_start = start_line
        current_line_count = 0

        for line in lines:
            current_lines.append(line)
            current_line_count += 1
            approx = len("\n".join(current_lines)) // 4

            if approx >= self.max_chunk_tokens:
                chunk_text = "\n".join(current_lines)
                result.append((chunk_text, current_start, current_start + current_line_count - 1))

                overlap_count = min(self.overlap_tokens, len(current_lines))
                current_lines = current_lines[-overlap_count:] if overlap_count > 0 else []
                current_start = current_start + current_line_count - overlap_count
                current_line_count = len(current_lines)

        if current_lines:
            chunk_text = "\n".join(current_lines)
            result.append((chunk_text, current_start, current_start + current_line_count - 1))

        return result

    def _chunk_recursive(self, doc: DocNode) -> list[Chunk]:
        """Fallback: split by character count with overlap."""
        content = doc.raw_content
        if not content.strip():
            return []

        max_chars = self.max_chunk_tokens * 4
        overlap_chars = self.overlap_tokens * 4

        chunks: list[Chunk] = []
        start = 0
        while start < len(content):
            end = start + max_chars
            chunk_text = content[start:end]

            if start > 0:
                chunk_text = content[start - overlap_chars : end]

            line_start = content[: start].count("\n")
            line_end = content[: start + len(chunk_text)].count("\n")

            links = self._extract_links(chunk_text)
            chunk = Chunk.create(
                doc_id=doc.doc_id,
                source_path=doc.source_path,
                heading_path=[doc.title] if doc.title else [],
                content=chunk_text,
                line_start=line_start,
                line_end=line_end,
                links=links,
            )
            chunks.append(chunk)

            if end >= len(content):
                break
            start = end

        return chunks

    def _extract_links(self, content: str) -> list[str]:
        """Extract markdown link targets from content."""
        return [m.group(2) for m in _MD_LINK_RE.finditer(content)]

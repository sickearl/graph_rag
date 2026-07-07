"""Reference extractor: walks markdown links in chunks to build graph edges.

For each chunk, examines outbound links (already extracted by the chunker)
and resolves them to target chunks. Supports:
  - Anchor links: #heading → same-doc chunk with matching heading
  - Relative file links: other.md → chunks from that document
  - Relative file + anchor: other.md#section → specific chunk
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from graph_rag.models import Chunk
from graph_rag.store.graph_store import GraphStore


def _normalize_heading(text: str) -> str:
    """Normalize a heading string for comparison (lowercase, strip punctuation).

    Markdown anchors typically use hyphens for spaces (e.g. "#jwt-validation"
    corresponds to heading "JWT Validation"). This function normalizes both
    to the same form by replacing non-alphanumeric chars with spaces, collapsing
    spaces, and lowercasing.
    """
    cleaned = re.sub(r"[^\w]", " ", text)
    cleaned = re.sub(r"\s+", " ", cleaned).lower().strip()
    return cleaned


def _resolve_anchor(anchor: str, chunks: list[Chunk]) -> Optional[Chunk]:
    """Find a chunk whose heading_path ends with the anchor text."""
    norm_anchor = _normalize_heading(anchor.lstrip("#"))
    if not norm_anchor:
        return None

    for chunk in chunks:
        if not chunk.heading_path:
            continue
        last_heading = _normalize_heading(chunk.heading_path[-1])
        if last_heading == norm_anchor:
            return chunk

    for chunk in chunks:
        for h in chunk.heading_path:
            if _normalize_heading(h) == norm_anchor:
                return chunk
    return None


def _resolve_file_path(link_target: str, source_path: str) -> Optional[str]:
    """Resolve a relative markdown link to an absolute path."""
    parsed = urlparse(link_target)
    if parsed.scheme or parsed.netloc:
        return None

    path_part = parsed.path
    if not path_part:
        return None

    if not Path(path_part).is_absolute():
        base_dir = Path(source_path).parent
        resolved = (base_dir / path_part).resolve()
    else:
        resolved = Path(path_part).resolve()

    if resolved.exists() and resolved.is_file():
        return str(resolved)
    return None


class ReferenceExtractor:
    """Extracts cross-references between chunks from markdown links.

    Builds Chunk-[references]->Chunk edges in the graph store by
    resolving outbound links to their target chunks.
    """

    def __init__(self, graph_store: GraphStore):
        self._graph = graph_store

    def extract_from_chunks(self, chunks: list[Chunk]) -> int:
        """Walk all chunks, resolve their links, and add reference edges.

        Args:
            chunks: All chunks from all documents (needed for cross-doc links).

        Returns:
            Number of reference edges added.
        """
        edges_added = 0

        chunks_by_source: dict[str, list[Chunk]] = {}
        for chunk in chunks:
            chunks_by_source.setdefault(chunk.source_path, []).append(chunk)

        for chunk in chunks:
            for link_target in chunk.links:
                target_chunk = self._resolve_link(link_target, chunk, chunks_by_source)
                if target_chunk and target_chunk.chunk_id != chunk.chunk_id:
                    self._graph.add_reference(
                        chunk.chunk_id,
                        target_chunk.chunk_id,
                        link_target=link_target,
                    )
                    edges_added += 1

        return edges_added

    def _resolve_link(
        self,
        link_target: str,
        source_chunk: Chunk,
        chunks_by_source: dict[str, list[Chunk]],
    ) -> Optional[Chunk]:
        """Resolve a single link target to a Chunk, or None."""
        parsed = urlparse(link_target)

        if parsed.scheme or parsed.netloc:
            return None

        anchor = parsed.fragment
        path_part = parsed.path

        if not path_part:
            same_doc_chunks = chunks_by_source.get(source_chunk.source_path, [])
            if anchor:
                return _resolve_anchor(anchor, same_doc_chunks)
            return None

        resolved_path = _resolve_file_path(link_target, source_chunk.source_path)
        if resolved_path is None:
            return None

        target_chunks = chunks_by_source.get(resolved_path, [])
        if not target_chunks:
            return None

        if anchor:
            return _resolve_anchor(anchor, target_chunks)
        return target_chunks[0]

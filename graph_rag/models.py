"""Data models for documents, chunks, entities, and relations."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Optional


def _hash_id(*parts: str) -> str:
    """Return a stable hash id from concatenated string parts."""
    raw = "\n".join(parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


@dataclass
class DocNode:
    """A parsed document, before chunking."""

    doc_id: str
    source_path: str
    source_type: str  # "markdown" | "text" | "pdf" | "docstring"
    title: Optional[str]
    raw_content: str
    metadata: dict = field(default_factory=dict)

    @classmethod
    def create(cls, source_path: str, source_type: str, content: str,
               title: Optional[str] = None, metadata: Optional[dict] = None) -> "DocNode":
        doc_id = _hash_id(source_path, content)
        return cls(
            doc_id=doc_id,
            source_path=source_path,
            source_type=source_type,
            title=title,
            raw_content=content,
            metadata=metadata or {},
        )


@dataclass
class Chunk:
    """A chunk of a document, ready for embedding and indexing."""

    chunk_id: str
    doc_id: str
    source_path: str
    heading_path: list[str]
    content: str
    line_start: int
    line_end: int
    links: list[str] = field(default_factory=list)
    embedding: Optional[list[float]] = None

    @classmethod
    def create(cls, doc_id: str, source_path: str, heading_path: list[str],
               content: str, line_start: int, line_end: int,
               links: Optional[list[str]] = None) -> "Chunk":
        chunk_id = _hash_id(doc_id, source_path, str(heading_path),
                            str(line_start), str(line_end))
        return cls(
            chunk_id=chunk_id,
            doc_id=doc_id,
            source_path=source_path,
            heading_path=heading_path,
            content=content,
            line_start=line_start,
            line_end=line_end,
            links=links or [],
        )


@dataclass
class Entity:
    """An entity extracted from one or more chunks by an LLM."""

    name: str
    type: str  # "concept" | "component" | "api" | "tool" | etc.
    description: str
    source_chunks: list[str] = field(default_factory=list)


@dataclass
class Relation:
    """A typed relationship between two entities."""

    source: str  # entity name
    target: str  # entity name
    type: str    # "uses" | "depends-on" | "extends" | "references" | etc.
    source_chunks: list[str] = field(default_factory=list)


@dataclass
class SearchResult:
    """A single retrieval result returned to the LLM client."""

    chunk_id: str
    source_path: str
    heading_path: list[str]
    content: str
    line_start: int
    line_end: int
    score: float
    citation: str
    related: list[str] = field(default_factory=list)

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


@dataclass
class Annotation:
    """A human-authored annotation linked to graph entities.

    Created when a user tells the LLM 'about X, annotate that Y'.
    The LLM extracts entities/relations from the annotation text and
    links the annotation to existing or newly-extracted entities.
    """

    annotation_id: str
    text: str
    about: str
    author: str
    target_entities: list[str] = field(default_factory=list)
    extracted_entities: list[Entity] = field(default_factory=list)
    extracted_relations: list[Relation] = field(default_factory=list)
    created_at: str = ""
    status: str = "active"  # "active" | "stale" | "orphaned"

    @classmethod
    def create(
        cls,
        text: str,
        about: str,
        author: str = "user",
        target_entities: Optional[list[str]] = None,
        extracted_entities: Optional[list[Entity]] = None,
        extracted_relations: Optional[list[Relation]] = None,
        created_at: str = "",
    ) -> "Annotation":
        annotation_id = _hash_id(text, about, author, created_at)
        return cls(
            annotation_id=annotation_id,
            text=text,
            about=about,
            author=author,
            target_entities=target_entities or [],
            extracted_entities=extracted_entities or [],
            extracted_relations=extracted_relations or [],
            created_at=created_at,
            status="active",
        )

    def to_dict(self) -> dict:
        return {
            "annotation_id": self.annotation_id,
            "text": self.text,
            "about": self.about,
            "author": self.author,
            "target_entities": list(self.target_entities),
            "extracted_entities": [
                {
                    "name": e.name,
                    "type": e.type,
                    "description": e.description,
                    "source_chunks": list(e.source_chunks),
                }
                for e in self.extracted_entities
            ],
            "extracted_relations": [
                {
                    "source": r.source,
                    "target": r.target,
                    "type": r.type,
                    "source_chunks": list(r.source_chunks),
                }
                for r in self.extracted_relations
            ],
            "created_at": self.created_at,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Annotation":
        extracted_entities = [
            Entity(
                name=e.get("name", ""),
                type=e.get("type", "concept"),
                description=e.get("description", ""),
                source_chunks=e.get("source_chunks", []),
            )
            for e in data.get("extracted_entities", [])
        ]
        extracted_relations = [
            Relation(
                source=r.get("source", ""),
                target=r.get("target", ""),
                type=r.get("type", "references"),
                source_chunks=r.get("source_chunks", []),
            )
            for r in data.get("extracted_relations", [])
        ]
        return cls(
            annotation_id=data["annotation_id"],
            text=data["text"],
            about=data.get("about", ""),
            author=data.get("author", "user"),
            target_entities=data.get("target_entities", []),
            extracted_entities=extracted_entities,
            extracted_relations=extracted_relations,
            created_at=data.get("created_at", ""),
            status=data.get("status", "active"),
        )

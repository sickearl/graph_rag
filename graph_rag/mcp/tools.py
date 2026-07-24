"""MCP tools for the graph-rag documentation memory server.

Tools exposed to LLM clients:
  - search_docs: hybrid vector+graph search
  - get_doc: retrieve a full document by path
  - add_doc: ingest a local file or folder
  - fetch_doc: fetch and ingest an external URL
  - list_sources: show registered sources
  - list_docs: list all ingested documents
  - graph_stats: graph and vector store statistics
  - rebuild: clear and reingest
"""

from __future__ import annotations

import asyncio
import hashlib
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

from graph_rag.config import AppConfig
from graph_rag.ingest.annotator import Annotator
from graph_rag.ingest.chunker import StructureAwareChunker
from graph_rag.ingest.entity_extractor import EntityExtractor
from graph_rag.ingest.parser import detect_source_type, parse_file
from graph_rag.ingest.reconciler import AnnotationReconciler
from graph_rag.ingest.references import ReferenceExtractor
from graph_rag.models import Annotation, Chunk, DocNode
from graph_rag.retrieval.hybrid import HybridRetriever
from graph_rag.store.annotation_store import AnnotationStore
from graph_rag.store.failed_chunks import FailedChunkStore
from graph_rag.store.graph_store import GraphStore
from graph_rag.store.registry import Registry
from graph_rag.store.vector_store import VectorStore


class ToolContext:
    """Holds all the services needed by MCP tools.

    Created once at server startup, then shared across all tool calls.
    """

    def __init__(self, config: AppConfig, project_dir: Path, memory_dir: Path):
        self.config = config
        self.project_dir = project_dir
        self.memory_dir = memory_dir

        self._vector_store: Optional[VectorStore] = None
        self._graph_store: Optional[GraphStore] = None
        self._registry: Optional[Registry] = None
        self._retriever: Optional[HybridRetriever] = None
        self._chunker: Optional[StructureAwareChunker] = None
        self._entity_extractor: Optional[EntityExtractor] = None
        self._annotation_store: Optional[AnnotationStore] = None
        self._annotator: Optional[Annotator] = None
        self._reconciler: Optional[AnnotationReconciler] = None
        self._failed_chunk_store: Optional[FailedChunkStore] = None

    @property
    def vector_store(self) -> VectorStore:
        if self._vector_store is None:
            self._vector_store = VectorStore(
                chroma_path=self.config.storage.chroma_path,
                embedding_model=self.config.embedding.model,
                embedding_provider=self.config.embedding.provider,
                embedding_api_key=self.config.embedding.api_key,
                embedding_base_url=self.config.embedding.base_url,
                embedding_dimensions=self.config.embedding.dimensions,
            )
        return self._vector_store

    @property
    def graph_store(self) -> GraphStore:
        if self._graph_store is None:
            self._graph_store = GraphStore(
                graph_path=self.config.storage.graph_path,
            )
        return self._graph_store

    @property
    def registry(self) -> Registry:
        if self._registry is None:
            self._registry = Registry(
                registry_path=self.config.storage.registry_path,
            )
        return self._registry

    @property
    def chunker(self) -> StructureAwareChunker:
        if self._chunker is None:
            self._chunker = StructureAwareChunker(
                max_chunk_tokens=self.config.chunking.max_chunk_tokens,
                overlap_tokens=self.config.chunking.overlap_tokens,
            )
        return self._chunker

    @property
    def entity_extractor(self) -> EntityExtractor:
        if self._entity_extractor is None:
            llm_cfg = self.config.llm
            ext_cfg = self.config.extraction
            self._entity_extractor = EntityExtractor(
                graph_store=self.graph_store,
                provider=llm_cfg.provider,
                model=llm_cfg.model,
                api_key=llm_cfg.api_key,
                base_url=llm_cfg.base_url,
                timeout=llm_cfg.timeout,
                max_retries=ext_cfg.max_retries,
                retry_base_delay=ext_cfg.retry_base_delay,
                rate_limit_delay=ext_cfg.rate_limit_delay,
                suppress_debug_info=llm_cfg.suppress_debug_info,
            )
        return self._entity_extractor

    @property
    def annotation_store(self) -> AnnotationStore:
        if self._annotation_store is None:
            self._annotation_store = AnnotationStore(
                annotations_path=self.config.storage.annotations_path,
            )
        return self._annotation_store

    @property
    def annotator(self) -> Annotator:
        if self._annotator is None:
            llm_cfg = self.config.llm
            ext_cfg = self.config.extraction
            self._annotator = Annotator(
                graph_store=self.graph_store,
                provider=llm_cfg.provider,
                model=llm_cfg.model,
                api_key=llm_cfg.api_key,
                base_url=llm_cfg.base_url,
                timeout=llm_cfg.timeout,
                max_retries=ext_cfg.max_retries,
                retry_base_delay=ext_cfg.retry_base_delay,
                suppress_debug_info=llm_cfg.suppress_debug_info,
            )
        return self._annotator

    @property
    def reconciler(self) -> AnnotationReconciler:
        if self._reconciler is None:
            self._reconciler = AnnotationReconciler(
                threshold=self.config.annotations.relink_threshold,
            )
        return self._reconciler

    @property
    def failed_chunk_store(self) -> FailedChunkStore:
        if self._failed_chunk_store is None:
            self._failed_chunk_store = FailedChunkStore(
                failed_chunks_path=self.config.storage.failed_chunks_path,
            )
        return self._failed_chunk_store

    @property
    def retriever(self) -> HybridRetriever:
        if self._retriever is None:
            self._retriever = HybridRetriever(
                vector_store=self.vector_store,
                graph_store=self.graph_store,
                top_k=self.config.retrieval.top_k,
                final_k=self.config.retrieval.final_k,
                graph_expansion_depth=self.config.retrieval.graph_expansion_depth,
                use_reranker=self.config.retrieval.reranker != "none",
            )
        return self._retriever

    def _resolve_source_files(self, path: str, glob_pattern: str) -> list[Path]:
        """Resolve a path + glob into a list of files."""
        p = Path(path)
        if not p.is_absolute():
            p = self.project_dir / p
        p = p.resolve()

        if p.is_file():
            return [p]
        if p.is_dir():
            return sorted(p.glob(glob_pattern))
        return []

    def _reconstruct_chunk(self, chunk_id: str) -> Optional[Chunk]:
        """Reconstruct a Chunk object from a graph store node.

        Used by retry_extraction to re-run entity extraction on chunks
        that are already in the graph store but lack entity/mention edges.
        """
        node = self.graph_store.get_node(chunk_id)
        if not node or node.get("node_type") != "chunk":
            return None
        return Chunk(
            chunk_id=chunk_id,
            doc_id="",
            source_path=node.get("source_path", ""),
            heading_path=node.get("heading_path", []),
            content=node.get("content", ""),
            line_start=node.get("line_start", 0),
            line_end=node.get("line_end", 0),
        )

    def _ingest_doc(self, doc: DocNode, source_name: str) -> int:
        """Ingest a single DocNode: chunk, embed, index, extract entities."""
        chunks = self.chunker.chunk(doc)
        self.vector_store.add_chunks(chunks)
        self.graph_store.add_chunks(chunks)

        content_hash = hashlib.sha256(doc.raw_content.encode("utf-8")).hexdigest()
        self.registry.add_document(
            doc_id=doc.doc_id,
            source_name=source_name,
            source_path=doc.source_path,
            doc_type=doc.source_type,
            title=doc.title,
            content_hash=content_hash,
        )
        return len(chunks)

    def _ingest_path(self, path: str, source_name: str, glob_pattern: str = "**/*.md") -> dict:
        """Ingest all files matching path + glob."""
        files = self._resolve_source_files(path, glob_pattern)
        if not files:
            return {"error": f"No files found at {path} with glob {glob_pattern}"}

        # Validate LLM API key before starting ingestion (if extraction enabled).
        # This prevents wasting time ingesting files when the key is bad.
        extraction_status = "ok"
        if self.config.extraction.enabled:
            print(f"{datetime.now():%H:%M:%S} Validating LLM API key...", flush=True)
            ok, err_msg = self.entity_extractor.validate_llm()
            if not ok:
                print(
                    f"{datetime.now():%H:%M:%S} [AUTH_ERROR] LLM API key validation failed. "
                    f"Ingestion aborted.",
                    flush=True,
                )
                print(f"{datetime.now():%H:%M:%S} {err_msg}", flush=True)
                print(f"{datetime.now():%H:%M:%S} Set LITELLM_API_KEY env var or llm.api_key in config.", flush=True)
                return {
                    "source": source_name,
                    "error": f"LLM authentication failed: {err_msg}",
                    "extraction_status": "auth_error",
                    "files_found": len(files),
                    "docs_ingested": 0,
                    "chunks_created": 0,
                    "reference_edges": 0,
                    "entities_extracted": 0,
                    "relations_extracted": 0,
                    "failures": [],
                }
            print(f"{datetime.now():%H:%M:%S} LLM API key valid.", flush=True)

        all_chunks = []
        docs_ingested = 0
        total_chunks = 0
        failures: list[dict] = []

        for fp in files:
            try:
                doc = parse_file(fp, source_name)
                if doc is None:
                    msg = f"[PARSE_ERROR] {fp.name} — unsupported or empty format"
                    print(f"{datetime.now():%H:%M:%S} {msg}", flush=True)
                    failures.append({"file": str(fp), "error": "parse returned None"})
                    continue
                chunks_added = self._ingest_doc(doc, source_name)
                all_chunks.extend(self.chunker.chunk(doc))
                docs_ingested += 1
                total_chunks += chunks_added
                print(f"{datetime.now():%H:%M:%S} [OK] {fp.name} — chunks={chunks_added}", flush=True)
            except Exception as e:
                msg = f"[INGEST_ERROR] {fp.name} — {e}"
                print(f"{datetime.now():%H:%M:%S} {msg}", flush=True)
                failures.append({"file": str(fp), "error": str(e)})
                continue

        if all_chunks:
            ref_ext = ReferenceExtractor(self.graph_store)
            ref_edges = ref_ext.extract_from_chunks(all_chunks)
            if self.config.extraction.enabled:
                try:
                    ent_count, rel_count, failed_chunks = (
                        self.entity_extractor.extract_from_chunks(all_chunks)
                    )
                    if failed_chunks:
                        print(
                            f"{datetime.now():%H:%M:%S} [EXTRACT_PARTIAL] "
                            f"{len(failed_chunks)} chunk(s) failed extraction",
                            flush=True,
                        )
                        extraction_status = "partial" if ent_count > 0 else "failed"
                    else:
                        extraction_status = "ok" if ent_count > 0 else "failed"
                except Exception as e:
                    if self.config.extraction.fail_gracefully:
                        print(
                            f"{datetime.now():%H:%M:%S} [EXTRACT_WARNING] "
                            f"{type(e).__name__}: {str(e)[:300]}",
                            flush=True,
                        )
                        ent_count = 0
                        rel_count = 0
                        failed_chunks = []
                        extraction_status = "failed"
                    else:
                        raise
            else:
                extraction_status = "disabled"
                ent_count = 0
                rel_count = 0
                failed_chunks = []
        else:
            ref_edges = 0
            ent_count = 0
            rel_count = 0
            failed_chunks = []
            extraction_status = "no_chunks"

        self.graph_store.save()
        self.registry.update_source_ingested(source_name, docs_ingested)

        # Persist failed chunk IDs for later retry (replace mode).
        if self.config.extraction.enabled and all_chunks:
            failed_entries = [
                {
                    "chunk_id": cid,
                    "source": source_name,
                    "source_path": next(
                        (c.source_path for c in all_chunks if c.chunk_id == cid),
                        "",
                    ),
                    "failed_at": datetime.now().isoformat(timespec="seconds"),
                }
                for cid in failed_chunks
            ]
            self.failed_chunk_store.save(failed_entries)
        else:
            self.failed_chunk_store.clear()

        failed = len(failures)
        skipped = len(files) - docs_ingested - failed
        print(
            f"{datetime.now():%H:%M:%S} Summary: {docs_ingested} ingested, "
            f"{failed} failed, {skipped} skipped",
            flush=True,
        )
        print(
            f"{datetime.now():%H:%M:%S} Extraction: {extraction_status} | "
            f"entities: {ent_count}, relations: {rel_count}, "
            f"chunks failed: {len(failed_chunks)}",
            flush=True,
        )

        return {
            "source": source_name,
            "files_found": len(files),
            "docs_ingested": docs_ingested,
            "chunks_created": total_chunks,
            "reference_edges": ref_edges,
            "entities_extracted": ent_count,
            "relations_extracted": rel_count,
            "chunks_failed_extraction": len(failed_chunks),
            "failed_chunk_ids": failed_chunks[:20],
            "extraction_status": extraction_status,
            "failures": failures,
        }

    def _reconcile_annotations(self) -> dict:
        """Reconcile annotations against the rebuilt graph.

        Auto-relinks high-confidence fuzzy matches, flags stale ones.
        Returns the reconciliation report as a dict.
        """
        if self.annotation_store.count() == 0:
            return {
                "annotations_total": 0,
                "annotations_valid": 0,
                "annotations_auto_relinked": 0,
                "annotations_stale": 0,
                "annotations_orphaned": 0,
                "stale_details": [],
                "auto_relinked": [],
            }

        report = self.reconciler.reconcile(
            annotation_store=self.annotation_store,
            graph_store=self.graph_store,
        )
        self.annotation_store.save()
        self.graph_store.save()
        return report.to_dict()


def search_docs(ctx: ToolContext, query: str, top_k: int = 5, mode: str = "hybrid") -> dict:
    """Search the documentation memory for relevant chunks.

    Args:
        query: Natural language search query.
        top_k: Maximum number of results to return.
        mode: Search mode - "hybrid" (vector+graph), "vector", or "graph".

    Returns:
        Dict with query, result_count, and results list.
    """
    results = ctx.retriever.search(query, mode=mode, top_k=top_k)
    return {
        "query": query,
        "mode": mode,
        "result_count": len(results),
        "results": [
            {
                "citation": r.citation,
                "content": r.content,
                "score": round(r.score, 4),
                "source_path": r.source_path,
                "heading_path": r.heading_path,
                "line_start": r.line_start,
                "line_end": r.line_end,
                "related": r.related,
            }
            for r in results
        ],
    }


def get_doc(ctx: ToolContext, source_path: str) -> dict:
    """Get the full content and metadata of a document by its path.

    Args:
        source_path: Path to the document file.

    Returns:
        Dict with document content, title, type, and metadata, or error.
    """
    p = Path(source_path)
    if not p.is_absolute():
        p = ctx.project_dir / p
    p = p.resolve()

    if not p.exists():
        return {"error": f"File not found: {source_path}"}

    doc = parse_file(p)
    if doc is None:
        return {"error": f"Failed to parse: {source_path}"}

    reg_doc = ctx.registry.get_document(doc.doc_id)
    return {
        "doc_id": doc.doc_id,
        "source_path": doc.source_path,
        "source_type": doc.source_type,
        "title": doc.title,
        "metadata": doc.metadata,
        "ingested": reg_doc is not None,
        "ingested_at": reg_doc["ingested_at"] if reg_doc else None,
        "content": doc.raw_content,
    }


def add_doc(ctx: ToolContext, path: str, source_name: str = "ad-hoc",
            recursive: bool = True) -> dict:
    """Ingest a local file or directory into the documentation memory.

    Args:
        path: Path to file or directory.
        source_name: Name to register this under in the source registry.
        recursive: If path is a directory, recurse into subdirectories.

    Returns:
        Ingestion summary dict.
    """
    p = Path(path)
    if not p.is_absolute():
        p = ctx.project_dir / p
    p = p.resolve()

    if not p.exists():
        return {"error": f"Path not found: {p}"}

    glob_pattern = "**/*.*" if recursive else "*.*"
    ctx.registry.register_source(source_name, str(p), glob_pattern, source_type="local")
    return ctx._ingest_path(str(p), source_name, glob_pattern)


def fetch_doc(ctx: ToolContext, url: str, source_name: str = "web") -> dict:
    """Fetch an external URL, parse its content, and ingest it.

    Uses trafilatura to extract main content from HTML pages.

    Args:
        url: URL to fetch and ingest.
        source_name: Source name for the registry.

    Returns:
        Ingestion summary dict.
    """
    import trafilatura

    downloaded = trafilatura.fetch_url(url)
    if not downloaded:
        return {"error": f"Failed to fetch URL: {url}"}

    content = trafilatura.extract(downloaded, include_links=True, include_tables=True)
    if not content:
        return {"error": f"Failed to extract content from: {url}"}

    from graph_rag.ingest.markdown_parser import _title_from_path
    from graph_rag.models import DocNode

    parsed = urlparse(url)
    title = Path(parsed.path).stem or url

    doc = DocNode.create(
        source_path=url,
        source_type="markdown",
        content=content,
        title=title,
        metadata={"url": url, "char_count": len(content)},
    )

    ctx.registry.register_source(source_name, url, "", source_type="web")
    chunks_added = ctx._ingest_doc(doc, source_name)

    chunks = ctx.chunker.chunk(doc)
    ref_ext = ReferenceExtractor(ctx.graph_store)
    ref_edges = ref_ext.extract_from_chunks(chunks)
    ent_count, rel_count, failed_chunks = ctx.entity_extractor.extract_from_chunks(chunks)
    if failed_chunks:
        print(
            f"{datetime.now():%H:%M:%S} [EXTRACT_PARTIAL] "
            f"{len(failed_chunks)} chunk(s) failed extraction",
            flush=True,
        )
    ctx.graph_store.save()
    ctx.registry.update_source_ingested(source_name, 1)

    # Persist failed chunk IDs for later retry (replace mode).
    if ctx.config.extraction.enabled:
        failed_entries = [
            {
                "chunk_id": cid,
                "source": source_name,
                "source_path": next(
                    (c.source_path for c in chunks if c.chunk_id == cid),
                    "",
                ),
                "failed_at": datetime.now().isoformat(timespec="seconds"),
            }
            for cid in failed_chunks
        ]
        ctx.failed_chunk_store.save(failed_entries)
    else:
        ctx.failed_chunk_store.clear()

    return {
        "url": url,
        "title": title,
        "chunks_created": chunks_added,
        "reference_edges": ref_edges,
        "entities_extracted": ent_count,
        "relations_extracted": rel_count,
        "chunks_failed_extraction": len(failed_chunks),
        "failed_chunk_ids": failed_chunks[:20],
    }


def list_sources(ctx: ToolContext) -> dict:
    """List all registered documentation sources.

    Returns:
        Dict with sources list including last-ingested timestamps.
    """
    sources = ctx.registry.list_sources()
    return {
        "source_count": len(sources),
        "sources": [
            {
                "name": s["name"],
                "path": s["path"],
                "glob": s["glob"],
                "source_type": s["source_type"],
                "doc_count": s["doc_count"],
                "last_ingested": s["last_ingested"],
            }
            for s in sources
        ],
    }


def list_docs(ctx: ToolContext, source: Optional[str] = None) -> dict:
    """List all ingested documents, optionally filtered by source.

    Args:
        source: Optional source name to filter by.

    Returns:
        Dict with document list.
    """
    docs = ctx.registry.list_documents(source)
    return {
        "doc_count": len(docs),
        "documents": [
            {
                "doc_id": d["doc_id"],
                "source_name": d["source_name"],
                "source_path": d["source_path"],
                "doc_type": d["doc_type"],
                "title": d["title"],
                "ingested_at": d["ingested_at"],
            }
            for d in docs
        ],
    }


def graph_stats(ctx: ToolContext) -> dict:
    """Get statistics about the graph and vector stores.

    Returns:
        Dict with node counts, edge counts, entity counts, and vector count.
    """
    gs = ctx.graph_store
    return {
        "graph": {
            "nodes": gs.node_count(),
            "edges": gs.edge_count(),
            "chunks": gs.chunk_count(),
            "entities": gs.entity_count(),
            "annotations": gs.annotation_count(),
        },
        "vector_store": {
            "chunks": ctx.vector_store.count(),
        },
        "registry": {
            "sources": len(ctx.registry.list_sources()),
            "documents": ctx.registry.doc_count(),
        },
        "annotations": {
            "total": ctx.annotation_store.count(),
        },
    }


def rebuild(ctx: ToolContext, source: Optional[str] = None) -> dict:
    """Clear and reingest documents from registered sources.

    After re-ingest, annotations are reconciled: high-confidence fuzzy
    matches are auto-relinked, stale ones are flagged for resolution.

    Args:
        source: Optional source name to rebuild. If None, rebuilds all.

    Returns:
        Dict with rebuild summary and annotation reconciliation report.
    """
    if source is None:
        ctx.vector_store.clear()
        ctx.graph_store.clear()
        all_chunks = ctx.graph_store.get_all_chunks()
        sources = ctx.registry.list_sources()
    else:
        src = ctx.registry.get_source(source)
        if src is None:
            return {"error": f"Source not found: {source}"}
        docs = ctx.registry.list_documents(source)
        for d in docs:
            ctx.vector_store.delete_by_doc(d["doc_id"])
        sources = [src]

    results: list[dict] = []
    for src in sources:
        result = ctx._ingest_path(src["path"], src["name"], src["glob"])
        results.append(result)

    reconciliation = ctx._reconcile_annotations()

    return {
        "rebuilt_sources": len(results),
        "results": results,
        "reconciliation": reconciliation,
    }


def add_annotation(
    ctx: ToolContext,
    text: str,
    about: str,
    entities: Optional[list[str]] = None,
    author: str = "user",
) -> dict:
    """Add a human-authored annotation linked to graph entities.

    The annotation text is embedded for vector search and linked to
    entities in the graph. If 'entities' is provided, they are used
    directly (fast path, no LLM call). Otherwise, the LLM interprets
    the 'about' context to determine target entities and extracts
    new entities/relations from the annotation text.

    Args:
        text: The annotation content.
        about: Context describing what the annotation is about.
        entities: Optional explicit entity names to link to.
        author: Author identifier (default: "user").

    Returns:
        Dict with annotation_id, target_entities, extracted entities/relations.
    """
    from graph_rag.store.annotation_store import AnnotationStore as _AS

    # If no explicit entities, validate LLM API key before interpretation
    # (the LLM is needed to resolve targets and extract entities).
    if entities is None:
        ok, err_msg = ctx.annotator.validate_llm()
        if not ok:
            return {
                "error": f"LLM authentication failed: {err_msg}",
                "hint": "Set LITELLM_API_KEY env var or llm.api_key in config, "
                        "or pass explicit 'entities' to skip the LLM call.",
            }

    created_at = _AS.now_iso()

    entities_extracted, relations_extracted, target_entities = ctx.annotator.interpret(
        text=text,
        about=about,
        explicit_targets=entities,
    )

    for entity in entities_extracted:
        ctx.graph_store.add_entity(entity)

    for relation in relations_extracted:
        ctx.graph_store.add_relation(relation)

    annotation = Annotation.create(
        text=text,
        about=about,
        author=author,
        target_entities=target_entities,
        extracted_entities=entities_extracted,
        extracted_relations=relations_extracted,
        created_at=created_at,
    )

    ctx.annotation_store.add(annotation)
    ctx.annotation_store.save()

    ctx.graph_store.add_annotation_node(annotation)
    for target in target_entities:
        ctx.graph_store.link_annotation_to_entity(
            annotation.annotation_id, target, "annotates"
        )
    for entity in entities_extracted:
        ctx.graph_store.link_annotation_to_entity(
            annotation.annotation_id, entity.name, "mentions"
        )
    ctx.graph_store.save()

    ctx.vector_store.add_annotation(annotation)

    return {
        "annotation_id": annotation.annotation_id,
        "text": text,
        "about": about,
        "author": author,
        "target_entities": target_entities,
        "extracted_entities": [
            {"name": e.name, "type": e.type, "description": e.description}
            for e in entities_extracted
        ],
        "extracted_relations": [
            {"source": r.source, "target": r.target, "type": r.type}
            for r in relations_extracted
        ],
        "status": "active",
    }


def list_annotations(
    ctx: ToolContext, status: Optional[str] = None
) -> dict:
    """List all annotations, optionally filtered by status.

    Args:
        status: Optional filter - "active", "stale", or "orphaned".

    Returns:
        Dict with annotation_count and annotations list.
    """
    annotations = ctx.annotation_store.list_all(status=status)
    return {
        "annotation_count": len(annotations),
        "annotations": [
            {
                "annotation_id": ann.annotation_id,
                "text": ann.text,
                "about": ann.about,
                "author": ann.author,
                "target_entities": ann.target_entities,
                "created_at": ann.created_at,
                "status": ann.status,
            }
            for ann in annotations
        ],
    }


def get_annotations(ctx: ToolContext, entity: str) -> dict:
    """Get all annotations linked to a specific entity.

    Args:
        entity: Entity name to look up.

    Returns:
        Dict with entity name and matching annotations.
    """
    annotations = ctx.annotation_store.get_by_entity(entity)
    return {
        "entity": entity,
        "annotation_count": len(annotations),
        "annotations": [
            {
                "annotation_id": ann.annotation_id,
                "text": ann.text,
                "about": ann.about,
                "author": ann.author,
                "target_entities": ann.target_entities,
                "created_at": ann.created_at,
                "status": ann.status,
            }
            for ann in annotations
        ],
    }


def resolve_annotation(
    ctx: ToolContext,
    annotation_id: str,
    action: str,
    new_entities: Optional[list[str]] = None,
) -> dict:
    """Resolve a stale annotation after rebuild reconciliation.

    Args:
        annotation_id: The annotation to resolve.
        action: "relink" | "keep_orphaned" | "delete".
        new_entities: Required for "relink" - entity names to link to.

    Returns:
        Dict with resolution result.
    """
    ann = ctx.annotation_store.get(annotation_id)
    if ann is None:
        return {"error": f"Annotation not found: {annotation_id}"}

    previous_entities = list(ann.target_entities)

    if action == "delete":
        ctx.annotation_store.delete(annotation_id)
        ctx.annotation_store.save()
        ctx.graph_store.remove_annotation_node(annotation_id)
        ctx.graph_store.save()
        ctx.vector_store.delete_annotation(annotation_id)
        return {
            "annotation_id": annotation_id,
            "action": "delete",
            "previous_entities": previous_entities,
            "status": "deleted",
        }

    if action == "keep_orphaned":
        ctx.annotation_store.update_status(annotation_id, "orphaned")
        ctx.annotation_store.save()
        return {
            "annotation_id": annotation_id,
            "action": "keep_orphaned",
            "previous_entities": previous_entities,
            "status": "orphaned",
        }

    if action == "relink":
        if not new_entities:
            return {"error": "new_entities required for relink action"}
        ctx.annotation_store.update_target_entities(annotation_id, new_entities)
        ctx.annotation_store.update_status(annotation_id, "active")
        ctx.annotation_store.save()

        ctx.graph_store.remove_annotation_node(annotation_id)
        ctx.graph_store.add_annotation_node(ann)
        for target in new_entities:
            ctx.graph_store.link_annotation_to_entity(
                annotation_id, target, "annotates"
            )
        ctx.graph_store.save()

        return {
            "annotation_id": annotation_id,
            "action": "relink",
            "previous_entities": previous_entities,
            "new_entities": new_entities,
            "status": "active",
        }

    return {"error": f"Unknown action: {action}. Use 'relink', 'keep_orphaned', or 'delete'."}


def retry_extraction(ctx: ToolContext, source: Optional[str] = None) -> dict:
    """Retry entity extraction for chunks that failed in a previous ingestion.

    Reads the failed-chunks file, reconstructs Chunk objects from the graph
    store, and re-runs entity extraction. Chunks that succeed are removed
    from the failed-chunks file; those that fail again remain.

    Args:
        ctx: The tool context.
        source: Optional source name filter. If None, retries all sources.

    Returns:
        Dict with retry summary: total_failed, retried, succeeded,
        still_failed, entities/relations counts, extraction_status.
    """
    entries = ctx.failed_chunk_store.load()
    if not entries:
        return {
            "total_failed": 0,
            "retried": 0,
            "succeeded": 0,
            "still_failed": 0,
            "entities_extracted": 0,
            "relations_extracted": 0,
            "extraction_status": "no_failed_chunks",
            "still_failed_ids": [],
        }

    if source:
        entries = [e for e in entries if e.get("source") == source]

    if not entries:
        return {
            "total_failed": 0,
            "retried": 0,
            "succeeded": 0,
            "still_failed": 0,
            "entities_extracted": 0,
            "relations_extracted": 0,
            "extraction_status": "no_failed_chunks",
            "still_failed_ids": [],
        }

    if not ctx.config.extraction.enabled:
        return {
            "total_failed": len(entries),
            "retried": 0,
            "succeeded": 0,
            "still_failed": len(entries),
            "entities_extracted": 0,
            "relations_extracted": 0,
            "extraction_status": "disabled",
            "still_failed_ids": [e["chunk_id"] for e in entries][:20],
        }

    # Validate LLM auth before retrying.
    print(f"{datetime.now():%H:%M:%S} Validating LLM API key for retry...", flush=True)
    ok, err_msg = ctx.entity_extractor.validate_llm()
    if not ok:
        print(f"{datetime.now():%H:%M:%S} [AUTH_ERROR] {err_msg}", flush=True)
        return {
            "total_failed": len(entries),
            "retried": 0,
            "succeeded": 0,
            "still_failed": len(entries),
            "entities_extracted": 0,
            "relations_extracted": 0,
            "extraction_status": "auth_error",
            "still_failed_ids": [e["chunk_id"] for e in entries][:20],
        }
    print(f"{datetime.now():%H:%M:%S} LLM API key valid.", flush=True)

    # Reconstruct Chunk objects from graph store.
    chunks_to_retry: list[Chunk] = []
    skipped_ids: list[str] = []
    for entry in entries:
        chunk = ctx._reconstruct_chunk(entry["chunk_id"])
        if chunk is None:
            skipped_ids.append(entry["chunk_id"])
            print(
                f"{datetime.now():%H:%M:%S} [SKIP] {entry['chunk_id']} "
                f"not found in graph store (removed?)",
                flush=True,
            )
        else:
            chunks_to_retry.append(chunk)

    if not chunks_to_retry:
        ctx.failed_chunk_store.clear()
        return {
            "total_failed": len(entries),
            "retried": 0,
            "succeeded": 0,
            "still_failed": 0,
            "skipped": len(skipped_ids),
            "entities_extracted": 0,
            "relations_extracted": 0,
            "extraction_status": "no_valid_chunks",
            "still_failed_ids": [],
        }

    print(
        f"{datetime.now():%H:%M:%S} Retrying extraction for "
        f"{len(chunks_to_retry)} chunk(s)...",
        flush=True,
    )

    total_ent, total_rel, still_failed = ctx.entity_extractor.extract_from_chunks(
        chunks_to_retry
    )

    ctx.graph_store.save()

    # Update failed-chunks file: keep only those still failing.
    if still_failed:
        still_failed_set = set(still_failed)
        remaining_entries = [
            e for e in entries
            if e["chunk_id"] in still_failed_set
        ]
        ctx.failed_chunk_store.save(remaining_entries)
        extraction_status = "partial" if total_ent > 0 else "failed"
    else:
        ctx.failed_chunk_store.clear()
        extraction_status = "ok"

    succeeded = len(chunks_to_retry) - len(still_failed)

    print(
        f"{datetime.now():%H:%M:%S} Retry: {succeeded} succeeded, "
        f"{len(still_failed)} still failed",
        flush=True,
    )

    return {
        "total_failed": len(entries),
        "retried": len(chunks_to_retry),
        "succeeded": succeeded,
        "still_failed": len(still_failed),
        "skipped": len(skipped_ids),
        "entities_extracted": total_ent,
        "relations_extracted": total_rel,
        "extraction_status": extraction_status,
        "still_failed_ids": still_failed[:20],
    }


TOOL_REGISTRY = {
    "search_docs": search_docs,
    "get_doc": get_doc,
    "add_doc": add_doc,
    "fetch_doc": fetch_doc,
    "list_sources": list_sources,
    "list_docs": list_docs,
    "graph_stats": graph_stats,
    "rebuild": rebuild,
    "add_annotation": add_annotation,
    "list_annotations": list_annotations,
    "get_annotations": get_annotations,
    "resolve_annotation": resolve_annotation,
    "retry_extraction": retry_extraction,
}

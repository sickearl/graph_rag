"""Vector store wrapper around ChromaDB for chunk embeddings."""

from __future__ import annotations

import json
from typing import Any, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer

from src.models import Chunk


class VectorStore:
    """ChromaDB-backed vector store for document chunks.

    Manages a persistent ChromaDB collection and a local sentence-transformers
    embedding model. Chunks are stored with their metadata for filtering
    and citation building.
    """

    def __init__(self, chroma_path: str, embedding_model: str = "all-MiniLM-L6-v2"):
        self._embedding_model_name = embedding_model
        self._model: Optional[SentenceTransformer] = None

        self._client = chromadb.PersistentClient(
            path=chroma_path,
            settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
        )
        self._collection = self._client.get_or_create_collection(
            name="chunks",
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(self._embedding_model_name)
        return self._model

    def add_chunks(self, chunks: list[Chunk]) -> int:
        """Embed and store chunks. Returns the number of chunks added."""
        if not chunks:
            return 0

        texts = [c.content for c in chunks]
        embeddings = self.model.encode(texts, show_progress_bar=False).tolist()

        ids = [c.chunk_id for c in chunks]
        metadatas = [
            {
                "doc_id": c.doc_id,
                "source_path": c.source_path,
                "heading_path": json.dumps(c.heading_path, ensure_ascii=False),
                "line_start": c.line_start,
                "line_end": c.line_end,
                "links": json.dumps(c.links, ensure_ascii=False),
            }
            for c in chunks
        ]

        existing = self._collection.get(ids=ids)
        if existing and existing["ids"]:
            self._collection.delete(ids=existing["ids"])

        self._collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        return len(chunks)

    def query(
        self, query_text: str, top_k: int = 20
    ) -> list[dict[str, Any]]:
        """Query the vector store for similar chunks.

        Returns a list of dicts with keys: chunk_id, content, score,
        source_path, heading_path, line_start, line_end, links.
        """
        query_embedding = self.model.encode([query_text], show_progress_bar=False).tolist()

        results = self._collection.query(
            query_embeddings=query_embedding,
            n_results=min(top_k, self._collection.count() or 1),
            include=["documents", "metadatas", "distances"],
        )

        if not results or not results["ids"] or not results["ids"][0]:
            return []

        output: list[dict[str, Any]] = []
        for i, chunk_id in enumerate(results["ids"][0]):
            meta = results["metadatas"][0][i]
            output.append({
                "chunk_id": chunk_id,
                "content": results["documents"][0][i],
                "score": 1.0 - results["distances"][0][i],
                "source_path": meta.get("source_path", ""),
                "heading_path": json.loads(meta.get("heading_path", "[]")),
                "line_start": meta.get("line_start", 0),
                "line_end": meta.get("line_end", 0),
                "links": json.loads(meta.get("links", "[]")),
            })
        return output

    def get_by_ids(self, chunk_ids: list[str]) -> list[dict[str, Any]]:
        """Retrieve chunks by their IDs."""
        if not chunk_ids:
            return []
        results = self._collection.get(ids=chunk_ids, include=["documents", "metadatas"])
        if not results or not results["ids"]:
            return []

        output: list[dict[str, Any]] = []
        for i, chunk_id in enumerate(results["ids"]):
            meta = results["metadatas"][i]
            output.append({
                "chunk_id": chunk_id,
                "content": results["documents"][i],
                "source_path": meta.get("source_path", ""),
                "heading_path": json.loads(meta.get("heading_path", "[]")),
                "line_start": meta.get("line_start", 0),
                "line_end": meta.get("line_end", 0),
                "links": json.loads(meta.get("links", "[]")),
            })
        return output

    def delete_by_doc(self, doc_id: str) -> int:
        """Delete all chunks belonging to a document. Returns count deleted."""
        results = self._collection.get(where={"doc_id": doc_id})
        if not results or not results["ids"]:
            return 0
        count = len(results["ids"])
        self._collection.delete(ids=results["ids"])
        return count

    def count(self) -> int:
        return self._collection.count()

    def clear(self) -> None:
        """Remove all chunks from the collection."""
        all_data = self._collection.get()
        if all_data and all_data["ids"]:
            self._collection.delete(ids=all_data["ids"])

    def close(self) -> None:
        """Release file handles held by the ChromaDB client.

        Important on Windows where file locks prevent temp dir cleanup.
        """
        try:
            self._client.reset()
        except Exception:
            pass

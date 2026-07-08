"""Vector store wrapper around ChromaDB for chunk embeddings.

Supports two embedding backends:
  - sentence-transformers (default, local, no API key needed)
  - litellm (remote: OpenAI, Azure, Cohere, etc. via API)
"""

from __future__ import annotations

import json
from typing import Any, Optional, Protocol

import chromadb
from chromadb.config import Settings as ChromaSettings

from graph_rag.models import Annotation, Chunk


class EmbeddingBackend(Protocol):
    """Abstract embedding interface: convert texts to vectors."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return a list of embedding vectors, one per input text."""
        ...


class LocalEmbeddingBackend:
    """Uses sentence-transformers for local, on-device embeddings."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self._model_name = model_name
        self._model = None

    def _load(self):
        from sentence_transformers import SentenceTransformer
        if self._model is None:
            self._model = SentenceTransformer(self._model_name)
        return self._model

    def embed(self, texts: list[str]) -> list[list[float]]:
        model = self._load()
        return model.encode(texts, show_progress_bar=False).tolist()


class LiteLLMEmbeddingBackend:
    """Uses litellm.embedding() for remote provider embeddings."""

    def __init__(
        self,
        provider: str,
        model: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        dimensions: Optional[int] = None,
    ):
        self._provider = provider
        self._model = model
        self._api_key = api_key
        self._base_url = base_url
        self._dimensions = dimensions

    def embed(self, texts: list[str]) -> list[list[float]]:
        import litellm

        model_str = (
            f"{self._provider}/{self._model}"
            if self._provider and self._provider != "sentence-transformers"
            else self._model
        )

        results: list[list[float]] = []
        for text in texts:
            kwargs: dict[str, Any] = {
                "model": model_str,
                "input": text,
                "api_key": self._api_key,
                "api_base": self._base_url,
            }
            if self._dimensions is not None:
                kwargs["dimensions"] = self._dimensions

            response = litellm.embedding(**kwargs)
            results.append(response.data[0]["embedding"])

        return results


def create_embedding_backend(
    provider: str = "sentence-transformers",
    model: str = "all-MiniLM-L6-v2",
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    dimensions: Optional[int] = None,
) -> EmbeddingBackend:
    """Factory: create the appropriate embedding backend based on provider."""
    if provider == "sentence-transformers" or provider == "local":
        return LocalEmbeddingBackend(model)
    return LiteLLMEmbeddingBackend(provider, model, api_key, base_url, dimensions)


class VectorStore:
    """ChromaDB-backed vector store for document chunks.

    Manages a persistent ChromaDB collection and an embedding backend
    (local sentence-transformers or remote via litellm). Chunks are
    stored with their metadata for filtering and citation building.
    """

    def __init__(
        self,
        chroma_path: str,
        embedding_model: str = "all-MiniLM-L6-v2",
        embedding_provider: str = "sentence-transformers",
        embedding_api_key: Optional[str] = None,
        embedding_base_url: Optional[str] = None,
        embedding_dimensions: Optional[int] = None,
        embedding_backend: Optional[EmbeddingBackend] = None,
    ):
        self._backend = embedding_backend or create_embedding_backend(
            provider=embedding_provider,
            model=embedding_model,
            api_key=embedding_api_key,
            base_url=embedding_base_url,
            dimensions=embedding_dimensions,
        )

        self._client = chromadb.PersistentClient(
            path=chroma_path,
            settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
        )
        self._collection = self._client.get_or_create_collection(
            name="chunks",
            metadata={"hnsw:space": "cosine"},
        )

    def _embed(self, texts: list[str]) -> list[list[float]]:
        """Embed texts using the configured backend."""
        return self._backend.embed(texts)

    def add_chunks(self, chunks: list[Chunk]) -> int:
        """Embed and store chunks. Returns the number of chunks added."""
        if not chunks:
            return 0

        texts = [c.content for c in chunks]
        embeddings = self._embed(texts)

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
        query_embedding = self._embed([query_text])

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
                "type": meta.get("type", "chunk"),
                "annotation_id": meta.get("annotation_id"),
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

    def add_annotation(self, annotation: Annotation) -> bool:
        """Embed and store an annotation as a searchable vector entry.

        Annotations are stored with metadata type='annotation' so they
        can be distinguished from document chunks in search results.
        """
        embedding = self._embed([annotation.text])[0]
        annotation_id = f"ann_{annotation.annotation_id}"

        existing = self._collection.get(ids=[annotation_id])
        if existing and existing["ids"]:
            self._collection.delete(ids=[annotation_id])

        self._collection.add(
            ids=[annotation_id],
            documents=[annotation.text],
            embeddings=[embedding],
            metadatas=[{
                "type": "annotation",
                "annotation_id": annotation.annotation_id,
                "author": annotation.author,
                "about": annotation.about,
                "source_path": f"annotation:{annotation.annotation_id}",
                "heading_path": json.dumps(["annotation"], ensure_ascii=False),
                "line_start": 0,
                "line_end": 0,
                "links": json.dumps([], ensure_ascii=False),
            }],
        )
        return True

    def delete_annotation(self, annotation_id: str) -> bool:
        """Delete an annotation from the vector store."""
        full_id = f"ann_{annotation_id}"
        existing = self._collection.get(ids=[full_id])
        if existing and existing["ids"]:
            self._collection.delete(ids=[full_id])
            return True
        return False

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

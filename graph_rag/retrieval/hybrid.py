"""Hybrid retrieval: vector search + graph traversal + reranking.

Retrieval pipeline:
  1. Vector search: embed query → top-K chunks from ChromaDB
  2. Graph expansion: for each top chunk, traverse [references] edges
     up to config depth → collect referenced chunks
  3. Entity match: if query text mentions known entities, fetch their
     source chunks
  4. Merge + dedupe all candidates
  5. Rerank with BM25
  6. Build citations and return SearchResult list
"""

from __future__ import annotations

from typing import Any, Optional

from graph_rag.models import SearchResult
from graph_rag.store.graph_store import GraphStore
from graph_rag.store.vector_store import VectorStore

from .citations import to_search_result
from .reranker import rerank


class HybridRetriever:
    """Combines vector search and graph traversal for document retrieval."""

    def __init__(
        self,
        vector_store: VectorStore,
        graph_store: GraphStore,
        top_k: int = 20,
        final_k: int = 5,
        graph_expansion_depth: int = 2,
        use_reranker: bool = True,
    ):
        self._vector = vector_store
        self._graph = graph_store
        self._top_k = top_k
        self._final_k = final_k
        self._expansion_depth = graph_expansion_depth
        self._use_reranker = use_reranker

    def search(
        self,
        query: str,
        mode: str = "hybrid",
        top_k: Optional[int] = None,
    ) -> list[SearchResult]:
        """Search the documentation memory.

        Args:
            query: Natural language query.
            mode: "hybrid" (vector + graph), "vector" (vector only),
                  or "graph" (entity-based graph traversal).
            top_k: Override final_k for this query.

        Returns:
            List of SearchResult with content, citations, and related chunks.
        """
        final_k = top_k or self._final_k

        if mode == "vector":
            candidates = self._vector_search(query)
        elif mode == "graph":
            candidates = self._graph_search(query)
        else:
            candidates = self._hybrid_search(query)

        if not candidates:
            return []

        if self._use_reranker and len(candidates) > 1:
            candidates = rerank(query, candidates, final_k=final_k)
        else:
            candidates.sort(key=lambda c: c.get("score", 0.0), reverse=True)
            candidates = candidates[:final_k]

        results: list[SearchResult] = []
        for candidate in candidates:
            chunk_id = candidate["chunk_id"]
            related: list[str] = []
            if mode != "vector":
                related = self._graph.get_references(chunk_id)

            score = candidate.get("combined_score", candidate.get("score", 0.0))
            results.append(to_search_result(candidate, score, related))

        return results

    def _vector_search(self, query: str) -> list[dict[str, Any]]:
        """Step 1: Vector search for top-K similar chunks."""
        return self._vector.query(query, top_k=self._top_k)

    def _graph_search(self, query: str) -> list[dict[str, Any]]:
        """Graph-only search: match entities mentioned in the query."""
        all_entities = self._graph.get_all_entities()
        if not all_entities:
            return []

        query_lower = query.lower()
        matched_chunk_ids: set[str] = set()

        for entity in all_entities:
            name = entity.get("name", "")
            if name and name.lower() in query_lower:
                chunks = self._graph.get_chunks_for_entity(name)
                matched_chunk_ids.update(chunks)
                neighbors = self._graph.get_neighbors(name, max_depth=self._expansion_depth)
                for n in neighbors:
                    node = self._graph.get_node(n)
                    if node and node.get("node_type") == "chunk":
                        matched_chunk_ids.add(n)

        if not matched_chunk_ids:
            return []

        chunks = self._vector.get_by_ids(list(matched_chunk_ids))
        for c in chunks:
            c["score"] = 0.5
        return chunks

    def _hybrid_search(self, query: str) -> list[dict[str, Any]]:
        """Full hybrid: vector search + graph expansion + entity match."""
        vector_results = self._vector_search(query)
        if not vector_results:
            return self._graph_search(query)

        candidate_ids: set[str] = {r["chunk_id"] for r in vector_results}
        candidates_by_id: dict[str, dict[str, Any]] = {
            r["chunk_id"]: r for r in vector_results
        }

        for result in vector_results:
            neighbors = self._graph.get_neighbors(
                result["chunk_id"],
                max_depth=self._expansion_depth,
            )
            neighbor_chunks = self._vector.get_by_ids(
                [n for n in neighbors if n not in candidate_ids]
            )
            for nc in neighbor_chunks:
                nc["score"] = result["score"] * 0.7
                candidates_by_id[nc["chunk_id"]] = nc
                candidate_ids.add(nc["chunk_id"])

        graph_results = self._graph_search(query)
        for gr in graph_results:
            if gr["chunk_id"] not in candidate_ids:
                candidates_by_id[gr["chunk_id"]] = gr
                candidate_ids.add(gr["chunk_id"])

        return list(candidates_by_id.values())

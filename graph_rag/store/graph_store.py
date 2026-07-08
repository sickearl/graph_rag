"""Graph store using NetworkX, persisted to JSON.

Node types:
  - Chunk  (id=chunk_id, attrs: source_path, heading_path, content, line_start, line_end)
  - Entity (id=entity_name, attrs: type, description)

Edge types:
  - Chunk --[references]--> Chunk  (from markdown link extraction)
  - Chunk --[mentions]--> Entity   (from LLM extraction)
  - Entity --[relation]--> Entity  (from LLM extraction, type stored as edge attr)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import networkx as nx

from graph_rag.models import Annotation, Chunk, Entity, Relation


class GraphStore:
    """NetworkX-based graph store with JSON persistence.

    The graph is a MultiDiGraph allowing multiple edges between the same
    pair of nodes (e.g., an entity pair with different relation types).
    """

    def __init__(self, graph_path: str):
        self._graph_path = Path(graph_path)
        self._graph: nx.MultiDiGraph = nx.MultiDiGraph()
        if self._graph_path.exists():
            self._load()

    def _load(self) -> None:
        data = json.loads(self._graph_path.read_text(encoding="utf-8"))
        self._graph = nx.node_link_graph(data, directed=True, multigraph=True)

    def save(self) -> None:
        self._graph_path.parent.mkdir(parents=True, exist_ok=True)
        data = nx.node_link_data(self._graph)
        self._graph_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    # -- Chunk nodes --

    def add_chunk(self, chunk: Chunk) -> None:
        self._graph.add_node(
            chunk.chunk_id,
            node_type="chunk",
            source_path=chunk.source_path,
            heading_path=chunk.heading_path,
            content=chunk.content,
            line_start=chunk.line_start,
            line_end=chunk.line_end,
        )

    def add_chunks(self, chunks: list[Chunk]) -> None:
        for chunk in chunks:
            self.add_chunk(chunk)

    # -- Entity nodes --

    def add_entity(self, entity: Entity) -> None:
        if entity.name in self._graph:
            existing = self._graph.nodes[entity.name]
            existing_chunks = set(existing.get("source_chunks", []))
            existing_chunks.update(entity.source_chunks)
            existing["source_chunks"] = list(existing_chunks)
            if entity.description and len(entity.description) > len(existing.get("description", "")):
                existing["description"] = entity.description
            existing["type"] = existing.get("type", entity.type) or entity.type
        else:
            self._graph.add_node(
                entity.name,
                node_type="entity",
                entity_type=entity.type,
                description=entity.description,
                source_chunks=list(entity.source_chunks),
            )

    # -- Reference edges (Chunk -> Chunk) --

    def add_reference(self, source_chunk_id: str, target_chunk_id: str, link_target: str = "") -> None:
        self._graph.add_edge(
            source_chunk_id,
            target_chunk_id,
            edge_type="references",
            link_target=link_target,
        )

    # -- Mention edges (Chunk -> Entity) --

    def add_mention(self, chunk_id: str, entity_name: str) -> None:
        self._graph.add_edge(chunk_id, entity_name, edge_type="mentions")

    # -- Relation edges (Entity -> Entity) --

    def add_relation(self, relation: Relation) -> None:
        self._graph.add_edge(
            relation.source,
            relation.target,
            edge_type="relation",
            relation_type=relation.type,
            source_chunks=list(relation.source_chunks),
        )

    # -- Queries --

    def get_neighbors(self, node_id: str, max_depth: int = 2) -> list[str]:
        """Return all node IDs reachable from node_id within max_depth hops."""
        if node_id not in self._graph:
            return []
        visited: set[str] = set()
        frontier = {node_id}
        for _ in range(max_depth):
            next_frontier: set[str] = set()
            for n in frontier:
                for neighbor in self._graph.successors(n):
                    if neighbor not in visited:
                        next_frontier.add(neighbor)
                for neighbor in self._graph.predecessors(n):
                    if neighbor not in visited:
                        next_frontier.add(neighbor)
            visited.update(frontier)
            frontier = next_frontier - visited
            if not frontier:
                break
        visited.discard(node_id)
        return list(visited)

    def get_chunks_for_entity(self, entity_name: str) -> list[str]:
        """Return chunk_ids that mention the given entity."""
        if entity_name not in self._graph:
            return []
        return [
            n for n in self._graph.predecessors(entity_name)
            if self._graph.nodes[n].get("node_type") == "chunk"
        ]

    def get_node(self, node_id: str) -> Optional[dict[str, Any]]:
        if node_id not in self._graph:
            return None
        return dict(self._graph.nodes[node_id])

    def get_all_entities(self) -> list[dict[str, Any]]:
        return [
            {"name": n, **dict(d)}
            for n, d in self._graph.nodes(data=True)
            if d.get("node_type") == "entity"
        ]

    def get_all_chunks(self) -> list[str]:
        return [
            n for n, d in self._graph.nodes(data=True)
            if d.get("node_type") == "chunk"
        ]

    def get_references(self, chunk_id: str) -> list[str]:
        """Return chunk_ids referenced by the given chunk."""
        if chunk_id not in self._graph:
            return []
        return [
            t for _, t, d in self._graph.edges(chunk_id, data=True)
            if d.get("edge_type") == "references"
        ]

    def node_count(self) -> int:
        return self._graph.number_of_nodes()

    def edge_count(self) -> int:
        return self._graph.number_of_edges()

    def entity_count(self) -> int:
        return sum(
            1 for _, d in self._graph.nodes(data=True)
            if d.get("node_type") == "entity"
        )

    def chunk_count(self) -> int:
        return sum(
            1 for _, d in self._graph.nodes(data=True)
            if d.get("node_type") == "chunk"
        )

    def delete_chunk(self, chunk_id: str) -> None:
        if chunk_id in self._graph:
            self._graph.remove_node(chunk_id)

    # -- Annotation nodes --

    def add_annotation_node(self, annotation: Annotation) -> None:
        """Add an annotation node to the graph."""
        self._graph.add_node(
            annotation.annotation_id,
            node_type="annotation",
            text=annotation.text,
            about=annotation.about,
            author=annotation.author,
            created_at=annotation.created_at,
        )

    def link_annotation_to_entity(
        self, annotation_id: str, entity_name: str, link_type: str = "annotates"
    ) -> None:
        """Create an edge from an annotation to an entity.

        link_type is "annotates" for target entities (what the annotation
        is about) or "mentions" for entities extracted from the annotation
        text.
        """
        self._graph.add_edge(
            annotation_id,
            entity_name,
            edge_type=link_type,
        )

    def get_annotations_for_entity(self, entity_name: str) -> list[str]:
        """Return annotation_ids that annotate the given entity."""
        if entity_name not in self._graph:
            return []
        return [
            n for n, _ in self._graph.in_edges(entity_name)
            if self._graph.nodes[n].get("node_type") == "annotation"
            and self._graph.edges[n, entity_name, 0].get("edge_type") == "annotates"
        ]

    def remove_annotation_node(self, annotation_id: str) -> None:
        """Remove an annotation node and all its edges from the graph."""
        if annotation_id in self._graph:
            self._graph.remove_node(annotation_id)

    def annotation_count(self) -> int:
        return sum(
            1 for _, d in self._graph.nodes(data=True)
            if d.get("node_type") == "annotation"
        )

    def get_all_entity_names(self) -> list[str]:
        """Return names of all entity nodes in the graph."""
        return [
            n for n, d in self._graph.nodes(data=True)
            if d.get("node_type") == "entity"
        ]

    def clear(self) -> None:
        self._graph.clear()

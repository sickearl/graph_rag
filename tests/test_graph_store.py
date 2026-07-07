"""Tests for graph_store.py: NetworkX + JSON persistence."""

from graph_rag.models import Chunk, Entity, Relation


class TestGraphStore:
    """Tests for GraphStore."""

    def test_add_chunk_creates_node(self, graph_store):
        #region Arrange
        chunk = Chunk.create("d1", "test.md", ["A"], "content", 1, 5)
        #endregion

        #region Act
        graph_store.add_chunk(chunk)
        #endregion

        #region Assert
        assert graph_store.node_count() == 1
        assert graph_store.chunk_count() == 1
        #endregion

    def test_add_entity_creates_node(self, graph_store):
        #region Arrange
        entity = Entity("OIDC", "protocol", "OpenID Connect", [])
        #endregion

        #region Act
        graph_store.add_entity(entity)
        #endregion

        #region Assert
        assert graph_store.entity_count() == 1
        #endregion

    def test_add_reference_creates_edge(self, graph_store):
        #region Arrange
        c1 = Chunk.create("d1", "test.md", ["A"], "content", 1, 5)
        c2 = Chunk.create("d1", "test.md", ["B"], "content", 6, 10)
        graph_store.add_chunks([c1, c2])
        #endregion

        #region Act
        graph_store.add_reference(c1.chunk_id, c2.chunk_id, "#b")
        #endregion

        #region Assert
        assert graph_store.edge_count() == 1
        refs = graph_store.get_references(c1.chunk_id)
        assert c2.chunk_id in refs
        #endregion

    def test_add_mention_and_relation(self, graph_store):
        #region Arrange
        chunk = Chunk.create("d1", "test.md", ["A"], "content", 1, 5)
        entity = Entity("OIDC", "protocol", "desc", [chunk.chunk_id])
        graph_store.add_chunk(chunk)
        graph_store.add_entity(entity)
        #endregion

        #region Act
        graph_store.add_mention(chunk.chunk_id, "OIDC")
        graph_store.add_relation(Relation("OIDC", "JWT", "uses", [chunk.chunk_id]))
        #endregion

        #region Assert
        oidc_chunks = graph_store.get_chunks_for_entity("OIDC")
        assert chunk.chunk_id in oidc_chunks
        assert graph_store.edge_count() == 2
        #endregion

    def test_get_neighbors(self, graph_store):
        #region Arrange
        c1 = Chunk.create("d1", "test.md", ["A"], "content", 1, 5)
        c2 = Chunk.create("d1", "test.md", ["B"], "content", 6, 10)
        graph_store.add_chunks([c1, c2])
        graph_store.add_reference(c1.chunk_id, c2.chunk_id)
        #endregion

        #region Act
        neighbors = graph_store.get_neighbors(c1.chunk_id, max_depth=2)
        #endregion

        #region Assert
        assert c2.chunk_id in neighbors
        #endregion

    def test_persistence(self, tmp_dir):
        #region Arrange
        from graph_rag.store.graph_store import GraphStore
        gs1 = GraphStore(str(tmp_dir / "graph.json"))
        chunk = Chunk.create("d1", "test.md", ["A"], "content", 1, 5)
        gs1.add_chunk(chunk)
        gs1.add_entity(Entity("Test", "concept", "desc", [chunk.chunk_id]))
        gs1.save()
        #endregion

        #region Act
        gs2 = GraphStore(str(tmp_dir / "graph.json"))
        #endregion

        #region Assert
        assert gs2.node_count() == 2
        assert gs2.chunk_count() == 1
        assert gs2.entity_count() == 1
        #endregion

    def test_clear(self, graph_store):
        #region Arrange
        chunk = Chunk.create("d1", "test.md", ["A"], "content", 1, 5)
        graph_store.add_chunk(chunk)
        #endregion

        #region Act
        graph_store.clear()
        #endregion

        #region Assert
        assert graph_store.node_count() == 0
        assert graph_store.edge_count() == 0
        #endregion

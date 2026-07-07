"""Tests for vector_store.py: ChromaDB wrapper."""

from src.models import Chunk


class TestVectorStore:
    """Tests for VectorStore."""

    def test_add_and_count(self, vector_store):
        #region Arrange
        c1 = Chunk.create("d1", "test.md", ["A"], "content one", 1, 5)
        c2 = Chunk.create("d1", "test.md", ["B"], "content two", 6, 10)
        #endregion

        #region Act
        vector_store.add_chunks([c1, c2])
        #endregion

        #region Assert
        assert vector_store.count() == 2
        #endregion

    def test_query_returns_relevant_results(self, vector_store):
        #region Arrange
        c1 = Chunk.create("d1", "test.md", ["Auth", "OIDC"],
                          "How to configure OIDC authentication", 1, 5)
        c2 = Chunk.create("d1", "test.md", ["Deploy"],
                          "Docker deployment instructions", 6, 10)
        vector_store.add_chunks([c1, c2])
        #endregion

        #region Act
        results = vector_store.query("how to configure OIDC", top_k=2)
        #endregion

        #region Assert
        assert len(results) >= 1
        assert results[0]["chunk_id"] == c1.chunk_id
        assert results[0]["score"] > results[1]["score"]
        #endregion

    def test_get_by_ids(self, vector_store):
        #region Arrange
        c1 = Chunk.create("d1", "test.md", ["A"], "content one", 1, 5)
        vector_store.add_chunks([c1])
        #endregion

        #region Act
        results = vector_store.get_by_ids([c1.chunk_id])
        #endregion

        #region Assert
        assert len(results) == 1
        assert results[0]["chunk_id"] == c1.chunk_id
        assert results[0]["content"] == "content one"
        #endregion

    def test_delete_by_doc(self, vector_store):
        #region Arrange
        c1 = Chunk.create("d1", "test.md", ["A"], "content one", 1, 5)
        c2 = Chunk.create("d2", "other.md", ["B"], "content two", 1, 5)
        vector_store.add_chunks([c1, c2])
        #endregion

        #region Act
        deleted = vector_store.delete_by_doc("d1")
        #endregion

        #region Assert
        assert deleted == 1
        assert vector_store.count() == 1
        #endregion

    def test_clear_removes_all(self, vector_store):
        #region Arrange
        c1 = Chunk.create("d1", "test.md", ["A"], "content one", 1, 5)
        vector_store.add_chunks([c1])
        #endregion

        #region Act
        vector_store.clear()
        #endregion

        #region Assert
        assert vector_store.count() == 0
        #endregion

    def test_upsert_replaces_existing(self, vector_store):
        #region Arrange
        c1 = Chunk.create("d1", "test.md", ["A"], "original content", 1, 5)
        vector_store.add_chunks([c1])
        c1_updated = Chunk.create("d1", "test.md", ["A"], "updated content", 1, 5)
        #endregion

        #region Act
        vector_store.add_chunks([c1_updated])
        #endregion

        #region Assert
        assert vector_store.count() == 1
        results = vector_store.get_by_ids([c1_updated.chunk_id])
        assert results[0]["content"] == "updated content"
        #endregion

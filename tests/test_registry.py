"""Tests for registry.py: SQLite source and document tracking."""


class TestRegistry:
    """Tests for Registry."""

    def test_register_source(self, registry):
        #region Arrange
        #endregion

        #region Act
        registry.register_source("test", "./docs", "**/*.md", "local")
        #endregion

        #region Assert
        src = registry.get_source("test")
        assert src is not None
        assert src["name"] == "test"
        assert src["path"] == "./docs"
        #endregion

    def test_list_sources(self, registry):
        #region Arrange
        registry.register_source("a", "./a", "**/*.md")
        registry.register_source("b", "./b", "**/*.txt")
        #endregion

        #region Act
        sources = registry.list_sources()
        #endregion

        #region Assert
        assert len(sources) == 2
        assert {s["name"] for s in sources} == {"a", "b"}
        #endregion

    def test_add_document(self, registry):
        #region Arrange
        registry.register_source("test", "./docs", "**/*.md")
        #endregion

        #region Act
        registry.add_document("d1", "test", "docs/a.md", "markdown", "Title A", "hash123")
        #endregion

        #region Assert
        doc = registry.get_document("d1")
        assert doc is not None
        assert doc["title"] == "Title A"
        assert doc["source_name"] == "test"
        #endregion

    def test_list_documents(self, registry):
        #region Arrange
        registry.register_source("test", "./docs", "**/*.md")
        registry.add_document("d1", "test", "a.md", "markdown", "A", "h1")
        registry.add_document("d2", "test", "b.md", "markdown", "B", "h2")
        #endregion

        #region Act
        docs = registry.list_documents()
        #endregion

        #region Assert
        assert len(docs) == 2
        #endregion

    def test_list_documents_filtered_by_source(self, registry):
        #region Arrange
        registry.register_source("s1", "./a", "**/*.md")
        registry.register_source("s2", "./b", "**/*.md")
        registry.add_document("d1", "s1", "a.md", "markdown", "A", "h1")
        registry.add_document("d2", "s2", "b.md", "markdown", "B", "h2")
        #endregion

        #region Act
        docs = registry.list_documents("s1")
        #endregion

        #region Assert
        assert len(docs) == 1
        assert docs[0]["source_name"] == "s1"
        #endregion

    def test_update_source_ingested(self, registry):
        #region Arrange
        registry.register_source("test", "./docs", "**/*.md")
        #endregion

        #region Act
        registry.update_source_ingested("test", 5)
        #endregion

        #region Assert
        src = registry.get_source("test")
        assert src["doc_count"] == 5
        assert src["last_ingested"] is not None
        #endregion

    def test_delete_source_cascades_documents(self, registry):
        #region Arrange
        registry.register_source("test", "./docs", "**/*.md")
        registry.add_document("d1", "test", "a.md", "markdown", "A", "h1")
        #endregion

        #region Act
        registry.delete_source("test")
        #endregion

        #region Assert
        assert registry.get_source("test") is None
        assert registry.doc_count() == 0
        #endregion

    def test_doc_count(self, registry):
        #region Arrange
        registry.register_source("test", "./docs", "**/*.md")
        registry.add_document("d1", "test", "a.md", "markdown", "A", "h1")
        registry.add_document("d2", "test", "b.md", "markdown", "B", "h2")
        #endregion

        #region Act
        count = registry.doc_count()
        #endregion

        #region Assert
        assert count == 2
        #endregion

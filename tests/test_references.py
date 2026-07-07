"""Tests for references.py: cross-reference extraction."""

from graph_rag.ingest.references import ReferenceExtractor, _normalize_heading, _resolve_anchor
from graph_rag.models import Chunk


class TestNormalizeHeading:
    """Tests for _normalize_heading()."""

    def test_lowercases_text(self):
        #region Arrange
        text = "JWT Validation"
        #endregion

        #region Act
        result = _normalize_heading(text)
        #endregion

        #region Assert
        assert result == "jwt validation"
        #endregion

    def test_strips_punctuation(self):
        #region Arrange
        text = "OIDC: Setup & Configuration!"
        #endregion

        #region Act
        result = _normalize_heading(text)
        #endregion

        #region Assert
        assert ":" not in result
        assert "!" not in result
        assert "&" not in result
        #endregion

    def test_hyphens_become_spaces(self):
        #region Arrange
        text = "jwt-validation"
        #endregion

        #region Act
        result = _normalize_heading(text)
        #endregion

        #region Assert
        assert result == "jwt validation"
        #endregion


class TestResolveAnchor:
    """Tests for _resolve_anchor()."""

    def test_finds_matching_heading(self):
        #region Arrange
        chunks = [
            Chunk.create("d1", "test.md", ["Root", "JWT Validation"], "content", 1, 5),
        ]
        #endregion

        #region Act
        result = _resolve_anchor("jwt-validation", chunks)
        #endregion

        #region Assert
        assert result is not None
        assert result.chunk_id == chunks[0].chunk_id
        #endregion

    def test_returns_none_when_no_match(self):
        #region Arrange
        chunks = [
            Chunk.create("d1", "test.md", ["Root", "Other"], "content", 1, 5),
        ]
        #endregion

        #region Act
        result = _resolve_anchor("nonexistent", chunks)
        #endregion

        #region Assert
        assert result is None
        #endregion


class TestReferenceExtractor:
    """Tests for ReferenceExtractor.extract_from_chunks()."""

    def test_adds_reference_for_anchor_link(self, graph_store):
        #region Arrange
        c1 = Chunk.create("d1", "docs/auth.md", ["Auth", "OIDC"],
                          "See [JWT](#jwt-validation)", 1, 5, ["#jwt-validation"])
        c2 = Chunk.create("d1", "docs/auth.md", ["Auth", "JWT Validation"],
                          "JWT content", 6, 10, [])
        graph_store.add_chunks([c1, c2])
        extractor = ReferenceExtractor(graph_store)
        #endregion

        #region Act
        edges = extractor.extract_from_chunks([c1, c2])
        #endregion

        #region Assert
        assert edges == 1
        refs = graph_store.get_references(c1.chunk_id)
        assert c2.chunk_id in refs
        #endregion

    def test_no_edges_when_no_links(self, graph_store):
        #region Arrange
        c1 = Chunk.create("d1", "test.md", ["A"], "content", 1, 5, [])
        graph_store.add_chunks([c1])
        extractor = ReferenceExtractor(graph_store)
        #endregion

        #region Act
        edges = extractor.extract_from_chunks([c1])
        #endregion

        #region Assert
        assert edges == 0
        #endregion

    def test_no_self_reference(self, graph_store):
        #region Arrange
        c1 = Chunk.create("d1", "test.md", ["A"], "See [self](#a)", 1, 5, ["#a"])
        graph_store.add_chunks([c1])
        extractor = ReferenceExtractor(graph_store)
        #endregion

        #region Act
        edges = extractor.extract_from_chunks([c1])
        #endregion

        #region Assert
        assert edges == 0
        #endregion

"""Tests for citations.py."""

from graph_rag.retrieval.citations import build_citation, to_search_result
from graph_rag.models import SearchResult


class TestBuildCitation:
    """Tests for build_citation()."""

    def test_full_citation_with_headings(self):
        #region Arrange
        #endregion

        #region Act
        citation = build_citation("docs/auth.md", ["Auth", "OIDC"], 6, 21)
        #endregion

        #region Assert
        assert "docs/auth.md" in citation
        assert "Auth > OIDC" in citation
        assert "(lines 6-21)" in citation
        #endregion

    def test_citation_without_headings(self):
        #region Arrange
        #endregion

        #region Act
        citation = build_citation("readme.md", [], 1, 50)
        #endregion

        #region Assert
        assert "readme.md" in citation
        assert "(lines 1-50)" in citation
        assert "[" not in citation
        #endregion

    def test_citation_without_line_numbers(self):
        #region Arrange
        #endregion

        #region Act
        citation = build_citation("doc.md", ["Title"], 0, 0)
        #endregion

        #region Assert
        assert "doc.md" in citation
        assert "Title" in citation
        #endregion

    def test_empty_citation(self):
        #region Arrange
        #endregion

        #region Act
        citation = build_citation("", [], 0, 0)
        #endregion

        #region Assert
        assert "(unknown)" in citation
        #endregion


class TestToSearchResult:
    """Tests for to_search_result()."""

    def test_converts_full_chunk_data(self):
        #region Arrange
        chunk_data = {
            "chunk_id": "abc123",
            "source_path": "docs/test.md",
            "heading_path": ["Title", "Section"],
            "content": "Some content here",
            "line_start": 10,
            "line_end": 20,
            "links": ["#other"],
        }
        #endregion

        #region Act
        result = to_search_result(chunk_data, 0.85, ["related1"])
        #endregion

        #region Assert
        assert isinstance(result, SearchResult)
        assert result.chunk_id == "abc123"
        assert result.source_path == "docs/test.md"
        assert result.heading_path == ["Title", "Section"]
        assert result.content == "Some content here"
        assert result.score == 0.85
        assert result.related == ["related1"]
        assert "docs/test.md" in result.citation
        #endregion

    def test_handles_missing_fields(self):
        #region Arrange
        chunk_data = {
            "chunk_id": "x",
            "source_path": "",
            "heading_path": [],
            "content": "",
            "line_start": 0,
            "line_end": 0,
            "links": [],
        }
        #endregion

        #region Act
        result = to_search_result(chunk_data, 0.0)
        #endregion

        #region Assert
        assert result.chunk_id == "x"
        assert result.related == []
        #endregion

"""Tests for markdown_parser.py."""

from graph_rag.ingest.markdown_parser import parse_markdown


class TestParseMarkdown:
    """Tests for parse_markdown() function."""

    def test_extracts_title_from_first_h1(self):
        #region Arrange
        content = "# My Title\n\nSome content"
        #endregion

        #region Act
        doc = parse_markdown("test.md", content)
        #endregion

        #region Assert
        assert doc.title == "My Title"
        assert doc.source_type == "markdown"
        #endregion

    def test_title_falls_back_to_filename_when_no_h1(self):
        #region Arrange
        content = "Some content without a heading"
        #endregion

        #region Act
        doc = parse_markdown("my-doc.md", content)
        #endregion

        #region Assert
        assert doc.title == "My Doc"
        #endregion

    def test_heading_counts_are_correct(self):
        #region Arrange
        content = "# Title\n\n## Section A\n\n## Section B\n\n### Sub\n"
        #endregion

        #region Act
        doc = parse_markdown("test.md", content)
        #endregion

        #region Assert
        assert doc.metadata["heading_counts"] == {"h1": 1, "h2": 2, "h3": 1}
        #endregion

    def test_line_count_metadata(self):
        #region Arrange
        content = "Line 1\nLine 2\nLine 3"
        #endregion

        #region Act
        doc = parse_markdown("test.md", content)
        #endregion

        #region Assert
        assert doc.metadata["line_count"] == 3
        #endregion

    def test_doc_id_is_stable(self):
        #region Arrange
        content = "# Title\n\nContent"
        #endregion

        #region Act
        doc1 = parse_markdown("test.md", content)
        doc2 = parse_markdown("test.md", content)
        #endregion

        #region Assert
        assert doc1.doc_id == doc2.doc_id
        #endregion

    def test_raw_content_preserved(self):
        #region Arrange
        content = "# Title\n\nContent with ```code```\n"
        #endregion

        #region Act
        doc = parse_markdown("test.md", content)
        #endregion

        #region Assert
        assert doc.raw_content == content
        #endregion

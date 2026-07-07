"""Tests for chunker.py: structure-aware chunking."""

from graph_rag.ingest.chunker import StructureAwareChunker
from graph_rag.models import DocNode


class TestStructureAwareChunker:
    """Tests for StructureAwareChunker."""

    def test_splits_by_headings(self):
        #region Arrange
        chunker = StructureAwareChunker(max_chunk_tokens=512, overlap_tokens=64)
        markdown = "# Title\n\nIntro\n\n## Section A\n\nContent A\n\n## Section B\n\nContent B"
        doc = DocNode.create("test.md", "markdown", markdown, title="Title")
        #endregion

        #region Act
        chunks = chunker.chunk(doc)
        #endregion

        #region Assert
        assert len(chunks) == 3
        assert chunks[0].heading_path == ["Title"]
        assert chunks[1].heading_path == ["Title", "Section A"]
        assert chunks[2].heading_path == ["Title", "Section B"]
        #endregion

    def test_preserves_line_numbers(self):
        #region Arrange
        chunker = StructureAwareChunker(max_chunk_tokens=512, overlap_tokens=64)
        markdown = "# Title\n\nIntro\n\n## Section A\n\nContent A"
        doc = DocNode.create("test.md", "markdown", markdown, title="Title")
        #endregion

        #region Act
        chunks = chunker.chunk(doc)
        #endregion

        #region Assert
        # First chunk covers lines 0-3 (heading, blank, intro, blank before next heading)
        assert chunks[0].line_start == 0
        assert chunks[0].line_end == 3
        # Second chunk starts at the "## Section A" heading (line 4)
        assert chunks[1].line_start == 4
        #endregion

    def test_extracts_markdown_links(self):
        #region Arrange
        chunker = StructureAwareChunker(max_chunk_tokens=512, overlap_tokens=64)
        markdown = "# Title\n\nSee [docs](other.md) and [section](#section-a)"
        doc = DocNode.create("test.md", "markdown", markdown, title="Title")
        #endregion

        #region Act
        chunks = chunker.chunk(doc)
        #endregion

        #region Assert
        assert "other.md" in chunks[0].links
        assert "#section-a" in chunks[0].links
        #endregion

    def test_handles_nested_headings(self):
        #region Arrange
        chunker = StructureAwareChunker(max_chunk_tokens=512, overlap_tokens=64)
        markdown = "# Root\n\n## A\n\n### A1\n\nContent\n\n## B\n\nContent"
        doc = DocNode.create("test.md", "markdown", markdown, title="Root")
        #endregion

        #region Act
        chunks = chunker.chunk(doc)
        #endregion

        #region Assert
        heading_paths = [c.heading_path for c in chunks]
        assert ["Root"] in heading_paths
        assert ["Root", "A"] in heading_paths
        assert ["Root", "A", "A1"] in heading_paths
        assert ["Root", "B"] in heading_paths
        #endregion

    def test_plain_text_uses_recursive_chunking(self):
        #region Arrange
        chunker = StructureAwareChunker(max_chunk_tokens=10, overlap_tokens=2)
        long_text = "Word " * 100
        doc = DocNode.create("test.txt", "text", long_text, title="Test")
        #endregion

        #region Act
        chunks = chunker.chunk(doc)
        #endregion

        #region Assert
        assert len(chunks) > 1
        assert all(c.content for c in chunks)
        #endregion

    def test_empty_content_returns_empty_list(self):
        #region Arrange
        chunker = StructureAwareChunker(max_chunk_tokens=512, overlap_tokens=64)
        doc = DocNode.create("test.md", "markdown", "", title="Empty")
        #endregion

        #region Act
        chunks = chunker.chunk(doc)
        #endregion

        #region Assert
        assert chunks == []
        #endregion

    def test_chunk_ids_are_unique(self, sample_doc, chunker):
        #region Arrange
        # sample_doc and chunker are fixtures
        #endregion

        #region Act
        chunks = chunker.chunk(sample_doc)
        #endregion

        #region Assert
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))
        #endregion

"""Tests for MCP tools: end-to-end tool functions."""

import json
from pathlib import Path

from graph_rag.config import load_config
from graph_rag.ingest.entity_extractor import EntityExtractor
from graph_rag.mcp.tools import ToolContext, search_docs, add_doc, graph_stats, list_sources, list_docs
from tests.conftest import mock_llm_callable, SAMPLE_MARKDOWN


class TestMcpTools:
    """Tests for MCP tool functions with mock LLM."""

    def _make_ctx(self, tmp_dir):
        """Create a ToolContext with config pointing to temp dirs."""
        config_yaml = tmp_dir / "config.yaml"
        config_yaml.write_text(
            f"storage:\n  memory_dir: '{tmp_dir / 'memory'}'\n"
            "llm:\n  provider: ollama\n  model: test\n"
            "embedding:\n  model: all-MiniLM-L6-v2\n",
            encoding="utf-8",
        )
        config, project_dir, memory_dir = load_config(str(config_yaml))
        ctx = ToolContext(config, project_dir, memory_dir)
        ctx._entity_extractor = EntityExtractor(
            ctx.graph_store, llm_callable=mock_llm_callable
        )
        return ctx

    def _cleanup_ctx(self, ctx):
        """Release file handles before temp dir cleanup."""
        if ctx._vector_store is not None:
            ctx._vector_store.close()

    def test_add_doc_ingests_markdown(self, tmp_dir):
        #region Arrange
        ctx = self._make_ctx(tmp_dir)
        doc_path = tmp_dir / "test.md"
        doc_path.write_text(SAMPLE_MARKDOWN, encoding="utf-8")
        #endregion

        #region Act
        result = add_doc(ctx, str(doc_path), source_name="test")
        #endregion

        #region Assert
        assert result["docs_ingested"] == 1
        assert result["chunks_created"] > 0
        assert result["entities_extracted"] > 0
        #endregion

    def test_search_docs_returns_results(self, tmp_dir):
        #region Arrange
        ctx = self._make_ctx(tmp_dir)
        doc_path = tmp_dir / "test.md"
        doc_path.write_text(SAMPLE_MARKDOWN, encoding="utf-8")
        add_doc(ctx, str(doc_path), source_name="test")
        #endregion

        #region Act
        result = search_docs(ctx, "OIDC configuration", top_k=3)
        #endregion

        #region Assert
        assert result["query"] == "OIDC configuration"
        assert result["result_count"] > 0
        assert "citation" in result["results"][0]
        assert "content" in result["results"][0]
        #endregion

    def test_graph_stats(self, tmp_dir):
        #region Arrange
        ctx = self._make_ctx(tmp_dir)
        doc_path = tmp_dir / "test.md"
        doc_path.write_text(SAMPLE_MARKDOWN, encoding="utf-8")
        add_doc(ctx, str(doc_path), source_name="test")
        #endregion

        #region Act
        result = graph_stats(ctx)
        #endregion

        #region Assert
        assert result["graph"]["chunks"] > 0
        assert result["graph"]["entities"] > 0
        assert result["vector_store"]["chunks"] > 0
        assert result["registry"]["documents"] > 0
        #endregion

    def test_list_sources(self, tmp_dir):
        #region Arrange
        ctx = self._make_ctx(tmp_dir)
        doc_path = tmp_dir / "test.md"
        doc_path.write_text(SAMPLE_MARKDOWN, encoding="utf-8")
        add_doc(ctx, str(doc_path), source_name="my-docs")
        #endregion

        #region Act
        result = list_sources(ctx)
        #endregion

        #region Assert
        assert result["source_count"] >= 1
        names = [s["name"] for s in result["sources"]]
        assert "my-docs" in names
        #endregion

    def test_list_docs(self, tmp_dir):
        #region Arrange
        ctx = self._make_ctx(tmp_dir)
        doc_path = tmp_dir / "test.md"
        doc_path.write_text(SAMPLE_MARKDOWN, encoding="utf-8")
        add_doc(ctx, str(doc_path), source_name="test")
        #endregion

        #region Act
        result = list_docs(ctx)
        #endregion

        #region Assert
        assert result["doc_count"] >= 1
        assert "documents" in result
        #endregion

    def test_search_with_vector_mode(self, tmp_dir):
        #region Arrange
        ctx = self._make_ctx(tmp_dir)
        doc_path = tmp_dir / "test.md"
        doc_path.write_text(SAMPLE_MARKDOWN, encoding="utf-8")
        add_doc(ctx, str(doc_path), source_name="test")
        #endregion

        #region Act
        result = search_docs(ctx, "authorization", top_k=3, mode="vector")
        #endregion

        #region Assert
        assert result["mode"] == "vector"
        assert result["result_count"] > 0
        #endregion

    def test_search_with_graph_mode(self, tmp_dir):
        #region Arrange
        ctx = self._make_ctx(tmp_dir)
        doc_path = tmp_dir / "test.md"
        doc_path.write_text(SAMPLE_MARKDOWN, encoding="utf-8")
        add_doc(ctx, str(doc_path), source_name="test")
        #endregion

        #region Act
        result = search_docs(ctx, "OIDC", top_k=3, mode="graph")
        #endregion

        #region Assert
        assert result["mode"] == "graph"
        #endregion

    def test_add_nonexistent_path_returns_error(self, tmp_dir):
        #region Arrange
        ctx = self._make_ctx(tmp_dir)
        #endregion

        #region Act
        result = add_doc(ctx, str(tmp_dir / "nonexistent.md"), source_name="test")
        #endregion

        #region Assert
        assert "error" in result
        #endregion

    def test_extraction_disabled_skips_entities(self, tmp_dir):
        #region Arrange
        ctx = self._make_ctx(tmp_dir)
        ctx.config.extraction.enabled = False
        doc_path = tmp_dir / "test.md"
        doc_path.write_text(SAMPLE_MARKDOWN, encoding="utf-8")
        #endregion

        #region Act
        result = add_doc(ctx, str(doc_path), source_name="test")
        #endregion

        #region Assert
        assert result["docs_ingested"] == 1
        assert result["chunks_created"] > 0
        assert result["entities_extracted"] == 0
        assert result["relations_extracted"] == 0
        #endregion

        #region Cleanup
        self._cleanup_ctx(ctx)
        #endregion

    def test_extraction_failure_is_graceful(self, tmp_dir):
        #region Arrange
        ctx = self._make_ctx(tmp_dir)

        def failing_llm(system_prompt: str, user_prompt: str) -> str:
            raise RuntimeError("LLM unavailable")

        ctx._entity_extractor = EntityExtractor(ctx.graph_store, llm_callable=failing_llm)
        doc_path = tmp_dir / "test.md"
        doc_path.write_text(SAMPLE_MARKDOWN, encoding="utf-8")
        #endregion

        #region Act
        result = add_doc(ctx, str(doc_path), source_name="test")
        #endregion

        #region Assert
        assert result["docs_ingested"] == 1
        assert result["chunks_created"] > 0
        assert result["entities_extracted"] == 0
        assert result["relations_extracted"] == 0
        #endregion

        #region Cleanup
        self._cleanup_ctx(ctx)
        #endregion

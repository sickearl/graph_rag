"""Tests for MCP tools: end-to-end tool functions."""

import json
from pathlib import Path

from graph_rag.config import load_config
from graph_rag.ingest.annotator import Annotator
from graph_rag.ingest.entity_extractor import EntityExtractor
from graph_rag.mcp.tools import (
    ToolContext,
    search_docs,
    add_doc,
    add_annotation,
    list_annotations,
    get_annotations,
    resolve_annotation,
    graph_stats,
    list_sources,
    list_docs,
    rebuild,
)
from tests.conftest import mock_llm_callable, SAMPLE_MARKDOWN


MOCK_ANNOTATION_RESPONSE = """```json
{
  "entities": [
    {"name": "Port 8766", "type": "config", "description": "Production port"}
  ],
  "relations": [
    {"source": "OIDC", "target": "Port 8766", "type": "configures"}
  ],
  "target_entities": ["OIDC"]
}
```"""


def mock_annotation_llm(system_prompt: str, user_prompt: str) -> str:
    return MOCK_ANNOTATION_RESPONSE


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

    def _make_ctx_with_annotator(self, tmp_dir):
        """Create a ToolContext with mock annotator."""
        ctx = self._make_ctx(tmp_dir)
        ctx._annotator = Annotator(
            ctx.graph_store, llm_callable=mock_annotation_llm
        )
        return ctx

    def test_add_annotation_with_explicit_entities(self, tmp_dir):
        #region Arrange
        ctx = self._make_ctx_with_annotator(tmp_dir)
        doc_path = tmp_dir / "test.md"
        doc_path.write_text(SAMPLE_MARKDOWN, encoding="utf-8")
        add_doc(ctx, str(doc_path), source_name="test")
        #endregion

        #region Act
        result = add_annotation(
            ctx,
            text="OIDC must use HTTPS in production",
            about="OIDC",
            entities=["OIDC"],
        )
        #endregion

        #region Assert
        assert "annotation_id" in result
        assert result["text"] == "OIDC must use HTTPS in production"
        assert result["status"] == "active"
        assert result["target_entities"] == ["OIDC"]
        #endregion

        #region Cleanup
        self._cleanup_ctx(ctx)
        #endregion

    def test_add_annotation_with_llm_resolution(self, tmp_dir):
        #region Arrange
        ctx = self._make_ctx_with_annotator(tmp_dir)
        doc_path = tmp_dir / "test.md"
        doc_path.write_text(SAMPLE_MARKDOWN, encoding="utf-8")
        add_doc(ctx, str(doc_path), source_name="test")
        #endregion

        #region Act
        result = add_annotation(
            ctx,
            text="Must configure port 8766 for production",
            about="OIDC configuration",
        )
        #endregion

        #region Assert
        assert "annotation_id" in result
        assert result["status"] == "active"
        assert "OIDC" in result["target_entities"]
        assert len(result["extracted_entities"]) >= 1
        assert any(
            e["name"] == "Port 8766" for e in result["extracted_entities"]
        )
        #endregion

        #region Cleanup
        self._cleanup_ctx(ctx)
        #endregion

    def test_list_annotations(self, tmp_dir):
        #region Arrange
        ctx = self._make_ctx_with_annotator(tmp_dir)
        doc_path = tmp_dir / "test.md"
        doc_path.write_text(SAMPLE_MARKDOWN, encoding="utf-8")
        add_doc(ctx, str(doc_path), source_name="test")
        add_annotation(ctx, "Note 1", "OIDC", entities=["OIDC"])
        add_annotation(ctx, "Note 2", "JWT", entities=["JWT"])
        #endregion

        #region Act
        result = list_annotations(ctx)
        #endregion

        #region Assert
        assert result["annotation_count"] == 2
        texts = {a["text"] for a in result["annotations"]}
        assert "Note 1" in texts
        assert "Note 2" in texts
        #endregion

        #region Cleanup
        self._cleanup_ctx(ctx)
        #endregion

    def test_list_annotations_with_status_filter(self, tmp_dir):
        #region Arrange
        ctx = self._make_ctx_with_annotator(tmp_dir)
        doc_path = tmp_dir / "test.md"
        doc_path.write_text(SAMPLE_MARKDOWN, encoding="utf-8")
        add_doc(ctx, str(doc_path), source_name="test")
        add_annotation(ctx, "Active note", "OIDC", entities=["OIDC"])
        #endregion

        #region Act
        active = list_annotations(ctx, status="active")
        stale = list_annotations(ctx, status="stale")
        #endregion

        #region Assert
        assert active["annotation_count"] == 1
        assert stale["annotation_count"] == 0
        #endregion

        #region Cleanup
        self._cleanup_ctx(ctx)
        #endregion

    def test_get_annotations_for_entity(self, tmp_dir):
        #region Arrange
        ctx = self._make_ctx_with_annotator(tmp_dir)
        doc_path = tmp_dir / "test.md"
        doc_path.write_text(SAMPLE_MARKDOWN, encoding="utf-8")
        add_doc(ctx, str(doc_path), source_name="test")
        add_annotation(ctx, "About OIDC", "OIDC", entities=["OIDC"])
        add_annotation(ctx, "About JWT", "JWT", entities=["JWT"])
        #endregion

        #region Act
        result = get_annotations(ctx, "OIDC")
        #endregion

        #region Assert
        assert result["entity"] == "OIDC"
        assert result["annotation_count"] == 1
        assert result["annotations"][0]["text"] == "About OIDC"
        #endregion

        #region Cleanup
        self._cleanup_ctx(ctx)
        #endregion

    def test_resolve_annotation_delete(self, tmp_dir):
        #region Arrange
        ctx = self._make_ctx_with_annotator(tmp_dir)
        doc_path = tmp_dir / "test.md"
        doc_path.write_text(SAMPLE_MARKDOWN, encoding="utf-8")
        add_doc(ctx, str(doc_path), source_name="test")
        ann_result = add_annotation(ctx, "To delete", "OIDC", entities=["OIDC"])
        ann_id = ann_result["annotation_id"]
        #endregion

        #region Act
        result = resolve_annotation(ctx, ann_id, "delete")
        #endregion

        #region Assert
        assert result["status"] == "deleted"
        assert ctx.annotation_store.get(ann_id) is None
        #endregion

        #region Cleanup
        self._cleanup_ctx(ctx)
        #endregion

    def test_resolve_annotation_relink(self, tmp_dir):
        #region Arrange
        ctx = self._make_ctx_with_annotator(tmp_dir)
        doc_path = tmp_dir / "test.md"
        doc_path.write_text(SAMPLE_MARKDOWN, encoding="utf-8")
        add_doc(ctx, str(doc_path), source_name="test")
        ann_result = add_annotation(ctx, "Note", "OIDC", entities=["OIDC"])
        ann_id = ann_result["annotation_id"]
        #endregion

        #region Act
        result = resolve_annotation(ctx, ann_id, "relink", ["JWT"])
        #endregion

        #region Assert
        assert result["status"] == "active"
        assert result["new_entities"] == ["JWT"]
        ann = ctx.annotation_store.get(ann_id)
        assert ann.target_entities == ["JWT"]
        #endregion

        #region Cleanup
        self._cleanup_ctx(ctx)
        #endregion

    def test_resolve_annotation_keep_orphaned(self, tmp_dir):
        #region Arrange
        ctx = self._make_ctx_with_annotator(tmp_dir)
        doc_path = tmp_dir / "test.md"
        doc_path.write_text(SAMPLE_MARKDOWN, encoding="utf-8")
        add_doc(ctx, str(doc_path), source_name="test")
        ann_result = add_annotation(ctx, "Orphan", "OIDC", entities=["OIDC"])
        ann_id = ann_result["annotation_id"]
        #endregion

        #region Act
        result = resolve_annotation(ctx, ann_id, "keep_orphaned")
        #endregion

        #region Assert
        assert result["status"] == "orphaned"
        ann = ctx.annotation_store.get(ann_id)
        assert ann.status == "orphaned"
        #endregion

        #region Cleanup
        self._cleanup_ctx(ctx)
        #endregion

    def test_annotation_appears_in_vector_search(self, tmp_dir):
        #region Arrange
        ctx = self._make_ctx_with_annotator(tmp_dir)
        doc_path = tmp_dir / "test.md"
        doc_path.write_text(SAMPLE_MARKDOWN, encoding="utf-8")
        add_doc(ctx, str(doc_path), source_name="test")
        add_annotation(
            ctx,
            text="The OIDC server must run on port 8766 in production",
            about="OIDC",
            entities=["OIDC"],
        )
        #endregion

        #region Act
        result = search_docs(ctx, "port 8766 production", top_k=10)
        #endregion

        #region Assert
        assert result["result_count"] > 0
        contents = [r["content"] for r in result["results"]]
        assert any("port 8766" in c.lower() for c in contents)
        #endregion

        #region Cleanup
        self._cleanup_ctx(ctx)
        #endregion

    def test_graph_stats_includes_annotations(self, tmp_dir):
        #region Arrange
        ctx = self._make_ctx_with_annotator(tmp_dir)
        doc_path = tmp_dir / "test.md"
        doc_path.write_text(SAMPLE_MARKDOWN, encoding="utf-8")
        add_doc(ctx, str(doc_path), source_name="test")
        add_annotation(ctx, "Test annotation", "OIDC", entities=["OIDC"])
        #endregion

        #region Act
        result = graph_stats(ctx)
        #endregion

        #region Assert
        assert "annotations" in result
        assert result["annotations"]["total"] == 1
        assert result["graph"]["annotations"] == 1
        #endregion

        #region Cleanup
        self._cleanup_ctx(ctx)
        #endregion

    def test_rebuild_includes_reconciliation(self, tmp_dir):
        #region Arrange
        ctx = self._make_ctx_with_annotator(tmp_dir)
        doc_path = tmp_dir / "test.md"
        doc_path.write_text(SAMPLE_MARKDOWN, encoding="utf-8")
        add_doc(ctx, str(doc_path), source_name="test")
        add_annotation(ctx, "Note about OIDC", "OIDC", entities=["OIDC"])
        #endregion

        #region Act
        result = rebuild(ctx)
        #endregion

        #region Assert
        assert "reconciliation" in result
        assert result["reconciliation"]["annotations_total"] >= 1
        #endregion

        #region Cleanup
        self._cleanup_ctx(ctx)
        #endregion

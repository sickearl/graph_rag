"""Tests for FailedChunkStore and retry_extraction tool."""

import json
from pathlib import Path

import pytest

from graph_rag.ingest.entity_extractor import EntityExtractor
from graph_rag.mcp.tools import ToolContext, retry_extraction
from graph_rag.models import Chunk
from graph_rag.store.failed_chunks import FailedChunkStore
from tests.conftest import mock_llm_callable, SAMPLE_MARKDOWN


class TestFailedChunkStore:
    """Tests for FailedChunkStore JSON persistence."""

    def test_save_and_load_roundtrip(self, tmp_dir):
        #region Arrange
        store = FailedChunkStore(str(tmp_dir / "failed_chunks.json"))
        entries = [
            {"chunk_id": "c1", "source": "docs", "source_path": "a.md", "failed_at": "2025-01-01T00:00:00"},
            {"chunk_id": "c2", "source": "docs", "source_path": "b.md", "failed_at": "2025-01-01T00:00:01"},
        ]
        #endregion

        #region Act
        store.save(entries)
        loaded = store.load()
        #endregion

        #region Assert
        assert len(loaded) == 2
        assert loaded[0]["chunk_id"] == "c1"
        assert loaded[1]["chunk_id"] == "c2"
        #endregion

    def test_load_returns_empty_when_file_missing(self, tmp_dir):
        #region Arrange
        store = FailedChunkStore(str(tmp_dir / "nonexistent.json"))
        #endregion

        #region Act
        loaded = store.load()
        #endregion

        #region Assert
        assert loaded == []
        #endregion

    def test_clear_deletes_file(self, tmp_dir):
        #region Arrange
        path = tmp_dir / "failed_chunks.json"
        store = FailedChunkStore(str(path))
        store.save([{"chunk_id": "c1", "source": "s", "failed_at": "x"}])
        assert path.exists()
        #endregion

        #region Act
        store.clear()
        #endregion

        #region Assert
        assert not path.exists()
        #endregion

    def test_save_empty_list_deletes_file(self, tmp_dir):
        #region Arrange
        path = tmp_dir / "failed_chunks.json"
        store = FailedChunkStore(str(path))
        store.save([{"chunk_id": "c1", "source": "s", "failed_at": "x"}])
        assert path.exists()
        #endregion

        #region Act
        store.save([])
        #endregion

        #region Assert
        assert not path.exists()
        #endregion

    def test_replace_overwrites_previous_content(self, tmp_dir):
        #region Arrange
        store = FailedChunkStore(str(tmp_dir / "failed_chunks.json"))
        store.save([
            {"chunk_id": "c1", "source": "s", "failed_at": "x"},
            {"chunk_id": "c2", "source": "s", "failed_at": "x"},
        ])
        #endregion

        #region Act
        store.replace([
            {"chunk_id": "c3", "source": "s", "failed_at": "y"},
        ])
        loaded = store.load()
        #endregion

        #region Assert
        assert len(loaded) == 1
        assert loaded[0]["chunk_id"] == "c3"
        #endregion


class TestRetryExtraction:
    """Tests for retry_extraction tool function."""

    def _make_ctx(self, tmp_dir):
        """Create a ToolContext with config pointing to temp dirs."""
        config_yaml = tmp_dir / "config.yaml"
        config_yaml.write_text(
            f"storage:\n  memory_dir: '{tmp_dir / 'memory'}'\n"
            "llm:\n  provider: ollama\n  model: test\n"
            "embedding:\n  model: all-MiniLM-L6-v2\n"
            "extraction:\n  enabled: true\n",
            encoding="utf-8",
        )
        from graph_rag.config import load_config
        config, project_dir, memory_dir = load_config(str(config_yaml))
        ctx = ToolContext(config, project_dir, memory_dir)
        ctx._entity_extractor = EntityExtractor(
            ctx.graph_store, llm_callable=mock_llm_callable,
            max_retries=0,
        )
        return ctx

    def _cleanup_ctx(self, ctx):
        if ctx._vector_store is not None:
            ctx._vector_store.close()

    def test_no_failed_chunks_returns_empty(self, tmp_dir):
        #region Arrange
        ctx = self._make_ctx(tmp_dir)
        #endregion

        #region Act
        result = retry_extraction(ctx)
        #endregion

        #region Assert
        assert result["extraction_status"] == "no_failed_chunks"
        assert result["total_failed"] == 0
        assert result["retried"] == 0
        #endregion

        self._cleanup_ctx(ctx)

    def test_retry_succeeds_for_all_chunks(self, tmp_dir):
        #region Arrange
        ctx = self._make_ctx(tmp_dir)
        # Add chunks to graph store
        c1 = Chunk.create("d1", "test.md", ["A"], "OIDC content", 1, 5)
        c2 = Chunk.create("d1", "test.md", ["B"], "JWT content", 6, 10)
        ctx.graph_store.add_chunks([c1, c2])
        ctx.graph_store.save()
        # Write failed chunks file
        ctx.failed_chunk_store.save([
            {"chunk_id": c1.chunk_id, "source": "test", "source_path": "test.md", "failed_at": "2025-01-01"},
            {"chunk_id": c2.chunk_id, "source": "test", "source_path": "test.md", "failed_at": "2025-01-01"},
        ])
        #endregion

        #region Act
        result = retry_extraction(ctx)
        #endregion

        #region Assert
        assert result["extraction_status"] == "ok"
        assert result["retried"] == 2
        assert result["succeeded"] == 2
        assert result["still_failed"] == 0
        assert result["entities_extracted"] > 0
        # File should be cleared
        assert ctx.failed_chunk_store.load() == []
        #endregion

        self._cleanup_ctx(ctx)

    def test_retry_partial_some_still_fail(self, tmp_dir):
        #region Arrange
        ctx = self._make_ctx(tmp_dir)
        c1 = Chunk.create("d1", "test.md", ["A"], "OIDC content", 1, 5)
        c2 = Chunk.create("d1", "test.md", ["B"], "JWT content", 6, 10)
        c3 = Chunk.create("d1", "test.md", ["C"], "Auth content", 11, 15)
        ctx.graph_store.add_chunks([c1, c2, c3])
        ctx.graph_store.save()

        call_count = {"n": 0}

        def fails_on_second(system_prompt: str, user_prompt: str) -> str:
            call_count["n"] += 1
            if call_count["n"] == 2:
                raise Exception("peer closed connection")
            from tests.conftest import MOCK_LLM_RESPONSE
            return MOCK_LLM_RESPONSE

        ctx._entity_extractor = EntityExtractor(
            ctx.graph_store, llm_callable=fails_on_second, max_retries=0,
        )

        ctx.failed_chunk_store.save([
            {"chunk_id": c1.chunk_id, "source": "test", "source_path": "test.md", "failed_at": "x"},
            {"chunk_id": c2.chunk_id, "source": "test", "source_path": "test.md", "failed_at": "x"},
            {"chunk_id": c3.chunk_id, "source": "test", "source_path": "test.md", "failed_at": "x"},
        ])
        #endregion

        #region Act
        result = retry_extraction(ctx)
        #endregion

        #region Assert
        assert result["extraction_status"] == "partial"
        assert result["retried"] == 3
        assert result["succeeded"] == 2
        assert result["still_failed"] == 1
        # File should still contain the failed one
        remaining = ctx.failed_chunk_store.load()
        assert len(remaining) == 1
        assert remaining[0]["chunk_id"] == result["still_failed_ids"][0]
        #endregion

        self._cleanup_ctx(ctx)

    def test_retry_skips_missing_chunks(self, tmp_dir):
        #region Arrange
        ctx = self._make_ctx(tmp_dir)
        c1 = Chunk.create("d1", "test.md", ["A"], "OIDC content", 1, 5)
        ctx.graph_store.add_chunks([c1])
        ctx.graph_store.save()

        ctx.failed_chunk_store.save([
            {"chunk_id": c1.chunk_id, "source": "test", "source_path": "test.md", "failed_at": "x"},
            {"chunk_id": "nonexistent", "source": "test", "source_path": "gone.md", "failed_at": "x"},
        ])
        #endregion

        #region Act
        result = retry_extraction(ctx)
        #endregion

        #region Assert
        assert result["retried"] == 1
        assert result["skipped"] == 1
        assert result["succeeded"] == 1
        # File should be cleared (the skipped one is gone too)
        assert ctx.failed_chunk_store.load() == []
        #endregion

        self._cleanup_ctx(ctx)

    def test_retry_filters_by_source(self, tmp_dir):
        #region Arrange
        ctx = self._make_ctx(tmp_dir)
        c1 = Chunk.create("d1", "test.md", ["A"], "OIDC content", 1, 5)
        c2 = Chunk.create("d2", "other.md", ["B"], "JWT content", 1, 5)
        ctx.graph_store.add_chunks([c1, c2])
        ctx.graph_store.save()

        ctx.failed_chunk_store.save([
            {"chunk_id": c1.chunk_id, "source": "docs", "source_path": "test.md", "failed_at": "x"},
            {"chunk_id": c2.chunk_id, "source": "other", "source_path": "other.md", "failed_at": "x"},
        ])
        #endregion

        #region Act
        result = retry_extraction(ctx, source="docs")
        #endregion

        #region Assert
        assert result["retried"] == 1
        assert result["succeeded"] == 1
        # c2 from "other" source should remain in the file
        remaining = ctx.failed_chunk_store.load()
        assert len(remaining) == 0
        #endregion

        self._cleanup_ctx(ctx)

    def test_retry_extraction_disabled(self, tmp_dir):
        #region Arrange
        config_yaml = tmp_dir / "config.yaml"
        config_yaml.write_text(
            f"storage:\n  memory_dir: '{tmp_dir / 'memory'}'\n"
            "llm:\n  provider: ollama\n  model: test\n"
            "embedding:\n  model: all-MiniLM-L6-v2\n"
            "extraction:\n  enabled: false\n",
            encoding="utf-8",
        )
        from graph_rag.config import load_config
        config, project_dir, memory_dir = load_config(str(config_yaml))
        ctx = ToolContext(config, project_dir, memory_dir)

        ctx.failed_chunk_store.save([
            {"chunk_id": "c1", "source": "test", "source_path": "a.md", "failed_at": "x"},
        ])
        #endregion

        #region Act
        result = retry_extraction(ctx)
        #endregion

        #region Assert
        assert result["extraction_status"] == "disabled"
        assert result["retried"] == 0
        assert result["still_failed"] == 1
        #endregion

        self._cleanup_ctx(ctx)

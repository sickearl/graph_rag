"""Tests for config.py: memory_dir resolution and fallback logic."""

import os
from pathlib import Path
from unittest.mock import patch

from src.config import load_config, resolve_memory_dir


class TestResolveMemoryDir:
    """Tests for resolve_memory_dir() with various inputs."""

    def test_null_falls_back_to_project_dir(self, tmp_dir):
        #region Arrange
        project_dir = tmp_dir / "myproject"
        project_dir.mkdir()
        #endregion

        #region Act
        result = resolve_memory_dir(None, project_dir)
        #endregion

        #region Assert
        assert result == (project_dir / "memory").resolve()
        assert result.exists()
        assert result.is_dir()
        #endregion

    def test_explicit_path_is_used(self, tmp_dir):
        #region Arrange
        project_dir = tmp_dir / "myproject"
        project_dir.mkdir()
        custom = tmp_dir / "custom_memory"
        #endregion

        #region Act
        result = resolve_memory_dir(str(custom), project_dir)
        #endregion

        #region Assert
        assert result == custom.resolve()
        assert result.exists()
        assert result.is_dir()
        #endregion

    def test_unwritable_configured_falls_back(self, tmp_dir):
        #region Arrange
        project_dir = tmp_dir / "myproject"
        project_dir.mkdir()
        (project_dir / "memory").mkdir(parents=True)
        bad_path = tmp_dir / "readonly"  # doesn't exist, will be created
        #endregion

        #region Act
        with patch("src.config._is_writable", return_value=False):
            result = resolve_memory_dir(str(bad_path), project_dir)
        #endregion

        #region Assert
        assert result == (project_dir / "memory").resolve()
        #endregion

    def test_env_var_override(self, tmp_dir, monkeypatch):
        #region Arrange
        config_yaml = tmp_dir / "config.yaml"
        config_yaml.write_text("llm:\n  provider: ollama\n", encoding="utf-8")
        custom_mem = tmp_dir / "env_memory"
        monkeypatch.setenv("MEMORY_DIR", str(custom_mem))
        #endregion

        #region Act
        config, project_dir, memory_dir = load_config(str(config_yaml))
        #endregion

        #region Assert
        assert memory_dir == custom_mem.resolve()
        assert config.storage.chroma_path == str(memory_dir / "chroma")
        assert config.storage.graph_path == str(memory_dir / "graph.json")
        assert config.storage.registry_path == str(memory_dir / "registry.db")
        #endregion

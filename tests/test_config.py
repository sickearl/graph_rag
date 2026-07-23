"""Tests for config.py: memory_dir resolution, layered config, and deep merge."""

import os
from pathlib import Path
from unittest.mock import patch

import pytest

import pytest

from graph_rag.config import (
    _deep_merge,
    find_config_files,
    get_user_config_dir,
    load_config,
    resolve_memory_dir,
)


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
        bad_path = tmp_dir / "readonly"
        #endregion

        #region Act
        with patch("graph_rag.config._is_writable", return_value=False):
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


class TestDeepMerge:
    """Tests for _deep_merge() function."""

    def test_nested_dict_is_merged_recursively(self):
        #region Arrange
        base = {"llm": {"provider": "ollama", "model": "llama3.1"}, "embedding": {"model": "all-MiniLM"}}
        override = {"llm": {"model": "gpt-4"}}
        #endregion

        #region Act
        result = _deep_merge(base, override)
        #endregion

        #region Assert
        assert result["llm"]["provider"] == "ollama"
        assert result["llm"]["model"] == "gpt-4"
        assert result["embedding"]["model"] == "all-MiniLM"
        #endregion

    def test_list_is_replaced_not_concatenated(self):
        #region Arrange
        base = {"sources": {"local": [{"name": "a", "path": "./a"}]}}
        override = {"sources": {"local": [{"name": "b", "path": "./b"}]}}
        #endregion

        #region Act
        result = _deep_merge(base, override)
        #endregion

        #region Assert
        assert len(result["sources"]["local"]) == 1
        assert result["sources"]["local"][0]["name"] == "b"
        #endregion

    def test_scalar_is_overwritten(self):
        #region Arrange
        base = {"retrieval": {"top_k": 20, "final_k": 5}}
        override = {"retrieval": {"top_k": 50}}
        #endregion

        #region Act
        result = _deep_merge(base, override)
        #endregion

        #region Assert
        assert result["retrieval"]["top_k"] == 50
        assert result["retrieval"]["final_k"] == 5
        #endregion

    def test_inputs_not_mutated(self):
        #region Arrange
        base = {"llm": {"model": "a"}}
        override = {"llm": {"model": "b"}}
        #endregion

        #region Act
        _deep_merge(base, override)
        #endregion

        #region Assert
        assert base["llm"]["model"] == "a"
        assert override["llm"]["model"] == "b"
        #endregion

    def test_new_key_added_from_override(self):
        #region Arrange
        base = {"llm": {"provider": "ollama"}}
        override = {"storage": {"memory_dir": "/tmp/mem"}}
        #endregion

        #region Act
        result = _deep_merge(base, override)
        #endregion

        #region Assert
        assert result["llm"]["provider"] == "ollama"
        assert result["storage"]["memory_dir"] == "/tmp/mem"
        #endregion


class TestGetUserConfigDir:
    """Tests for get_user_config_dir()."""

    def test_returns_path_object(self):
        #region Arrange
        #endregion

        #region Act
        result = get_user_config_dir()
        #endregion

        #region Assert
        assert isinstance(result, Path)
        assert "graph-rag" in str(result).lower() or "graph_rag" in str(result).lower()
        #endregion

    def test_respects_xdg_config_home(self, tmp_dir, monkeypatch):
        #region Arrange
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_dir / "xdg"))
        monkeypatch.delenv("APPDATA", raising=False)
        #endregion

        #region Act
        result = get_user_config_dir()
        #endregion

        #region Assert
        assert result == Path(tmp_dir / "xdg" / "graph-rag")
        #endregion

    def test_respects_appdata_on_windows(self, tmp_dir, monkeypatch):
        #region Arrange
        monkeypatch.setenv("APPDATA", str(tmp_dir / "appdata"))
        monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
        #endregion

        #region Act
        with patch("graph_rag.config.os.name", "nt"):
            result = get_user_config_dir()
        #endregion

        #region Assert
        assert result == Path(tmp_dir / "appdata" / "graph-rag")
        #endregion


class TestFindConfigFiles:
    """Tests for find_config_files() layered discovery."""

    def test_explicit_config_replaces_repo_config(self, tmp_dir, monkeypatch):
        #region Arrange
        repo_dir = tmp_dir / "repo"
        repo_dir.mkdir()
        (repo_dir / "config.yaml").write_text("llm:\n  provider: ollama\n", encoding="utf-8")
        explicit = tmp_dir / "explicit.yaml"
        explicit.write_text("llm:\n  provider: openai\n", encoding="utf-8")
        monkeypatch.chdir(repo_dir)
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_dir / "no_xdg"))
        #endregion

        #region Act
        files = find_config_files(str(explicit))
        #endregion

        #region Assert
        assert explicit.resolve() in [f.resolve() for f in files]
        assert (repo_dir / "config.yaml").resolve() not in [f.resolve() for f in files]
        #endregion

    def test_graph_rag_config_env_var_replaces_repo_config(self, tmp_dir, monkeypatch):
        #region Arrange
        repo_dir = tmp_dir / "repo"
        repo_dir.mkdir()
        (repo_dir / "config.yaml").write_text("llm:\n  provider: ollama\n", encoding="utf-8")
        env_cfg = tmp_dir / "env_config.yaml"
        env_cfg.write_text("llm:\n  provider: azure\n", encoding="utf-8")
        monkeypatch.chdir(repo_dir)
        monkeypatch.setenv("GRAPH_RAG_CONFIG", str(env_cfg))
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_dir / "no_xdg"))
        #endregion

        #region Act
        files = find_config_files()
        #endregion

        #region Assert
        assert env_cfg.resolve() in [f.resolve() for f in files]
        assert (repo_dir / "config.yaml").resolve() not in [f.resolve() for f in files]
        #endregion

    def test_repo_config_found_when_no_explicit(self, tmp_dir, monkeypatch):
        #region Arrange
        repo_dir = tmp_dir / "repo"
        repo_dir.mkdir()
        (repo_dir / "config.yaml").write_text("llm:\n  provider: ollama\n", encoding="utf-8")
        monkeypatch.chdir(repo_dir)
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_dir / "no_xdg"))
        monkeypatch.delenv("GRAPH_RAG_CONFIG", raising=False)
        #endregion

        #region Act
        files = find_config_files()
        #endregion

        #region Assert
        assert (repo_dir / "config.yaml").resolve() in [f.resolve() for f in files]
        #endregion

    def test_user_config_merged_with_repo_config(self, tmp_dir, monkeypatch):
        #region Arrange
        user_dir = tmp_dir / "xdg" / "graph-rag"
        user_dir.mkdir(parents=True)
        (user_dir / "config.yaml").write_text(
            "llm:\n  provider: ollama\n  model: llama3.1\n", encoding="utf-8"
        )
        repo_dir = tmp_dir / "repo"
        repo_dir.mkdir()
        (repo_dir / "config.yaml").write_text(
            "llm:\n  model: gpt-4\n", encoding="utf-8"
        )
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_dir / "xdg"))
        monkeypatch.chdir(repo_dir)
        monkeypatch.delenv("GRAPH_RAG_CONFIG", raising=False)
        #endregion

        #region Act
        files = find_config_files()
        #endregion

        #region Assert
        resolved_files = [f.resolve() for f in files]
        assert (user_dir / "config.yaml").resolve() in resolved_files
        assert (repo_dir / "config.yaml").resolve() in resolved_files
        user_idx = resolved_files.index((user_dir / "config.yaml").resolve())
        repo_idx = resolved_files.index((repo_dir / "config.yaml").resolve())
        assert user_idx < repo_idx
        #endregion

    def test_returns_empty_when_no_config_files(self, tmp_dir, monkeypatch):
        #region Arrange
        empty_dir = tmp_dir / "empty"
        empty_dir.mkdir()
        monkeypatch.chdir(empty_dir)
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_dir / "no_xdg"))
        monkeypatch.delenv("GRAPH_RAG_CONFIG", raising=False)
        #endregion

        #region Act
        files = find_config_files()
        #endregion

        #region Assert
        assert files == []
        #endregion


class TestLayeredLoadConfig:
    """Tests for load_config() with layered merging."""

    def test_explicit_config_overrides_repo_config(self, tmp_dir, monkeypatch):
        #region Arrange
        repo_dir = tmp_dir / "repo"
        repo_dir.mkdir()
        (repo_dir / "config.yaml").write_text(
            "llm:\n  provider: ollama\n  model: llama3.1\n", encoding="utf-8"
        )
        explicit = tmp_dir / "explicit.yaml"
        explicit.write_text("llm:\n  model: gpt-4\n", encoding="utf-8")
        monkeypatch.chdir(repo_dir)
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_dir / "no_xdg"))
        #endregion

        #region Act
        config, project_dir, memory_dir = load_config(str(explicit))
        #endregion

        #region Assert
        assert config.llm.provider == "ollama"
        assert config.llm.model == "gpt-4"
        assert project_dir == explicit.parent.resolve()
        #endregion

    def test_user_config_merged_under_repo_config(self, tmp_dir, monkeypatch):
        #region Arrange
        user_dir = tmp_dir / "xdg" / "graph-rag"
        user_dir.mkdir(parents=True)
        (user_dir / "config.yaml").write_text(
            "llm:\n  provider: ollama\n  model: llama3.1\n  timeout: 300\n", encoding="utf-8"
        )
        repo_dir = tmp_dir / "repo"
        repo_dir.mkdir()
        (repo_dir / "config.yaml").write_text(
            "llm:\n  model: gpt-4\n", encoding="utf-8"
        )
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_dir / "xdg"))
        monkeypatch.chdir(repo_dir)
        monkeypatch.delenv("GRAPH_RAG_CONFIG", raising=False)
        #endregion

        #region Act
        config, project_dir, memory_dir = load_config()
        #endregion

        #region Assert
        assert config.llm.provider == "ollama"
        assert config.llm.model == "gpt-4"
        assert config.llm.timeout == 300
        assert project_dir == repo_dir.resolve()
        #endregion

    def test_env_var_overrides_config_file(self, tmp_dir, monkeypatch):
        #region Arrange
        config_yaml = tmp_dir / "config.yaml"
        config_yaml.write_text(
            "llm:\n  provider: ollama\n  model: llama3.1\n", encoding="utf-8"
        )
        monkeypatch.setenv("LITELLM_MODEL", "claude-3")
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_dir / "no_xdg"))
        #endregion

        #region Act
        config, _, _ = load_config(str(config_yaml))
        #endregion

        #region Assert
        assert config.llm.model == "claude-3"
        assert config.llm.provider == "ollama"
        #endregion

    def test_sources_list_replaced_not_concatenated(self, tmp_dir, monkeypatch):
        #region Arrange
        user_dir = tmp_dir / "xdg" / "graph-rag"
        user_dir.mkdir(parents=True)
        (user_dir / "config.yaml").write_text(
            "sources:\n  local:\n    - name: user-docs\n      path: ./user-docs\n",
            encoding="utf-8",
        )
        repo_dir = tmp_dir / "repo"
        repo_dir.mkdir()
        (repo_dir / "config.yaml").write_text(
            "sources:\n  local:\n    - name: repo-docs\n      path: ./repo-docs\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_dir / "xdg"))
        monkeypatch.chdir(repo_dir)
        monkeypatch.delenv("GRAPH_RAG_CONFIG", raising=False)
        #endregion

        #region Act
        config, _, _ = load_config()
        #endregion

        #region Assert
        assert len(config.sources.local) == 1
        assert config.sources.local[0].name == "repo-docs"
        #endregion

    def test_no_config_files_uses_defaults(self, tmp_dir, monkeypatch):
        #region Arrange
        empty_dir = tmp_dir / "empty"
        empty_dir.mkdir()
        monkeypatch.chdir(empty_dir)
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_dir / "no_xdg"))
        monkeypatch.delenv("GRAPH_RAG_CONFIG", raising=False)
        monkeypatch.delenv("MEMORY_DIR", raising=False)
        #endregion

        #region Act
        config, project_dir, memory_dir = load_config()
        #endregion

        #region Assert
        assert config.llm.provider == "ollama"
        assert config.llm.model == "llama3.1"
        assert config.embedding.model == "all-MiniLM-L6-v2"
        assert project_dir == empty_dir.resolve()
        #endregion

    def test_graph_rag_config_env_var_loads_config(self, tmp_dir, monkeypatch):
        #region Arrange
        env_cfg = tmp_dir / "env_config.yaml"
        env_cfg.write_text(
            "llm:\n  provider: azure\n  model: gpt-4o\n", encoding="utf-8"
        )
        monkeypatch.setenv("GRAPH_RAG_CONFIG", str(env_cfg))
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_dir / "no_xdg"))
        #endregion

        #region Act
        config, project_dir, _ = load_config()
        #endregion

        #region Assert
        assert config.llm.provider == "azure"
        assert config.llm.model == "gpt-4o"
        assert project_dir == env_cfg.parent.resolve()
        #endregion


class TestDotenvLoading:
    """Tests for .env file loading via python-dotenv in load_config()."""

    # Env vars that load_dotenv() may set; cleaned up after each test
    # to prevent leakage into other test classes.
    _DOTENV_VARS = (
        "LITELLM_PROVIDER", "LITELLM_MODEL", "LITELLM_API_KEY", "LITELLM_BASE_URL",
        "EMBEDDING_PROVIDER", "EMBEDDING_MODEL", "EMBEDDING_API_KEY",
        "EMBEDDING_BASE_URL", "MEMORY_DIR", "GRAPH_RAG_CONFIG",
    )

    @pytest.fixture(autouse=True)
    def _cleanup_dotenv_env(self):
        yield
        for var in self._DOTENV_VARS:
            os.environ.pop(var, None)

    def test_env_file_in_cwd_is_loaded(self, tmp_dir, monkeypatch):
        #region Arrange
        deploy_dir = tmp_dir / "deploy"
        deploy_dir.mkdir()
        (deploy_dir / ".env").write_text(
            "LITELLM_PROVIDER=anthropic\n"
            "LITELLM_MODEL=claude-3-opus\n"
            "LITELLM_API_KEY=sk-ant-test\n",
            encoding="utf-8",
        )
        (deploy_dir / "config.yaml").write_text(
            "llm:\n  provider: ollama\n  model: llama3.1\n", encoding="utf-8"
        )
        monkeypatch.chdir(deploy_dir)
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_dir / "no_xdg"))
        monkeypatch.delenv("GRAPH_RAG_CONFIG", raising=False)
        monkeypatch.delenv("LITELLM_PROVIDER", raising=False)
        monkeypatch.delenv("LITELLM_MODEL", raising=False)
        monkeypatch.delenv("LITELLM_API_KEY", raising=False)
        #endregion

        #region Act
        config, _, _ = load_config()
        #endregion

        #region Assert
        assert config.llm.provider == "anthropic"
        assert config.llm.model == "claude-3-opus"
        assert config.llm.api_key == "sk-ant-test"
        #endregion

    def test_shell_env_overrides_env_file(self, tmp_dir, monkeypatch):
        #region Arrange
        deploy_dir = tmp_dir / "deploy"
        deploy_dir.mkdir()
        (deploy_dir / ".env").write_text(
            "LITELLM_MODEL=from-env-file\n", encoding="utf-8"
        )
        (deploy_dir / "config.yaml").write_text(
            "llm:\n  model: from-yaml\n", encoding="utf-8"
        )
        monkeypatch.chdir(deploy_dir)
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_dir / "no_xdg"))
        monkeypatch.delenv("GRAPH_RAG_CONFIG", raising=False)
        monkeypatch.setenv("LITELLM_MODEL", "from-shell")
        #endregion

        #region Act
        config, _, _ = load_config()
        #endregion

        #region Assert
        assert config.llm.model == "from-shell"
        #endregion

    def test_no_env_file_no_error(self, tmp_dir, monkeypatch):
        #region Arrange
        empty_dir = tmp_dir / "empty"
        empty_dir.mkdir()
        (empty_dir / "config.yaml").write_text(
            "llm:\n  provider: ollama\n  model: llama3.1\n", encoding="utf-8"
        )
        monkeypatch.chdir(empty_dir)
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_dir / "no_xdg"))
        monkeypatch.delenv("GRAPH_RAG_CONFIG", raising=False)
        monkeypatch.delenv("LITELLM_PROVIDER", raising=False)
        monkeypatch.delenv("LITELLM_MODEL", raising=False)
        monkeypatch.delenv("MEMORY_DIR", raising=False)
        #endregion

        #region Act
        config, _, _ = load_config()
        #endregion

        #region Assert
        assert config.llm.provider == "ollama"
        assert config.llm.model == "llama3.1"
        #endregion

    def test_env_file_in_parent_directory_found(self, tmp_dir, monkeypatch):
        #region Arrange
        deploy_dir = tmp_dir / "deploy"
        subdir = deploy_dir / "subdir"
        subdir.mkdir(parents=True)
        (deploy_dir / ".env").write_text(
            "LITELLM_API_KEY=sk-parent-dir\n", encoding="utf-8"
        )
        (deploy_dir / "config.yaml").write_text(
            "llm:\n  provider: ollama\n", encoding="utf-8"
        )
        monkeypatch.chdir(subdir)
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_dir / "no_xdg"))
        monkeypatch.delenv("GRAPH_RAG_CONFIG", raising=False)
        monkeypatch.delenv("LITELLM_API_KEY", raising=False)
        #endregion

        #region Act
        config, _, _ = load_config(str(deploy_dir / "config.yaml"))
        #endregion

        #region Assert
        assert config.llm.api_key == "sk-parent-dir"
        #endregion

    def test_env_file_embedding_vars_loaded(self, tmp_dir, monkeypatch):
        #region Arrange
        deploy_dir = tmp_dir / "deploy"
        deploy_dir.mkdir()
        (deploy_dir / ".env").write_text(
            "EMBEDDING_PROVIDER=openai\n"
            "EMBEDDING_MODEL=text-embedding-3-small\n"
            "EMBEDDING_API_KEY=sk-emb-test\n"
            "EMBEDDING_BASE_URL=https://custom.example.com\n",
            encoding="utf-8",
        )
        (deploy_dir / "config.yaml").write_text(
            "embedding:\n  provider: local\n  model: all-MiniLM-L6-v2\n",
            encoding="utf-8",
        )
        monkeypatch.chdir(deploy_dir)
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_dir / "no_xdg"))
        monkeypatch.delenv("GRAPH_RAG_CONFIG", raising=False)
        for v in ("EMBEDDING_PROVIDER", "EMBEDDING_MODEL",
                  "EMBEDDING_API_KEY", "EMBEDDING_BASE_URL"):
            monkeypatch.delenv(v, raising=False)
        #endregion

        #region Act
        config, _, _ = load_config()
        #endregion

        #region Assert
        assert config.embedding.provider == "openai"
        assert config.embedding.model == "text-embedding-3-small"
        assert config.embedding.api_key == "sk-emb-test"
        assert config.embedding.base_url == "https://custom.example.com"
        #endregion

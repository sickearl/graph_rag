"""Configuration loader with memory directory resolution and fallback."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel, Field


class LLMConfig(BaseModel):
    provider: str = "ollama"
    model: str = "llama3.1"
    base_url: Optional[str] = "http://localhost:11434"
    api_key: Optional[str] = None
    timeout: int = 300


class EmbeddingConfig(BaseModel):
    model: str = "all-MiniLM-L6-v2"
    dimensions: Optional[int] = None


class StorageConfig(BaseModel):
    memory_dir: Optional[str] = None
    chroma_path: Optional[str] = None
    graph_path: Optional[str] = None
    registry_path: Optional[str] = None


class ChunkingConfig(BaseModel):
    strategy: str = "heading"
    max_chunk_tokens: int = 512
    overlap_tokens: int = 64


class RetrievalConfig(BaseModel):
    top_k: int = 20
    final_k: int = 5
    graph_expansion_depth: int = 2
    reranker: str = "bm25"


class HttpConfig(BaseModel):
    enabled: bool = True
    host: str = "127.0.0.1"
    port: int = 8765


class McpConfig(BaseModel):
    stdio: bool = True
    http: HttpConfig = HttpConfig()


class LocalSource(BaseModel):
    name: str
    path: str
    glob: str = "**/*.md"


class SourcesConfig(BaseModel):
    local: list[LocalSource] = Field(default_factory=list)


class AppConfig(BaseModel):
    llm: LLMConfig = LLMConfig()
    embedding: EmbeddingConfig = EmbeddingConfig()
    storage: StorageConfig = StorageConfig()
    chunking: ChunkingConfig = ChunkingConfig()
    retrieval: RetrievalConfig = RetrievalConfig()
    mcp: McpConfig = McpConfig()
    sources: SourcesConfig = SourcesConfig()


def _is_writable(path: Path) -> bool:
    """Return True if we can create a test file in the given directory."""
    try:
        test_file = path / ".write_test"
        test_file.touch()
        test_file.unlink()
        return True
    except OSError:
        return False


def resolve_memory_dir(configured: Optional[str], project_dir: Path) -> Path:
    """Resolve the memory directory path with fallback to <project_dir>/memory/.

    Rules:
    - If configured is set and the path is writable, use it.
    - If configured is set but not writable (or creation fails), fall back.
    - If configured is None, use <project_dir>/memory/.
    - The resolved directory is created if it does not exist.
    """
    if configured:
        candidate = Path(os.path.expandvars(configured)).expanduser()
        try:
            candidate.mkdir(parents=True, exist_ok=True)
        except OSError:
            candidate = None
        if candidate is not None and _is_writable(candidate):
            return candidate.resolve()

    fallback = project_dir / "memory"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback.resolve()


def _find_project_dir(start: Optional[Path] = None) -> Path:
    """Return the project root directory (where config.yaml lives)."""
    current = (start or Path.cwd()).resolve()
    for candidate in [current, *current.parents]:
        if (candidate / "config.yaml").exists() or (candidate / "pyproject.toml").exists():
            return candidate
    return Path.cwd().resolve()


def load_config(config_path: Optional[str | Path] = None) -> tuple[AppConfig, Path, Path]:
    """Load configuration from YAML file and env overrides.

    Returns:
        Tuple of (config, resolved_project_dir, resolved_memory_dir).
    """
    project_dir = _find_project_dir(Path(config_path) if config_path else None)

    config_file = Path(config_path) if config_path else project_dir / "config.yaml"
    raw: dict = {}
    if config_file.exists():
        with open(config_file, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

    config = AppConfig(**raw)

    # Env overrides
    if env_mem := os.environ.get("MEMORY_DIR"):
        if env_mem.strip():
            config.storage.memory_dir = env_mem
    if env_model := os.environ.get("EMBEDDING_MODEL"):
        if env_model.strip():
            config.embedding.model = env_model
    if env_provider := os.environ.get("LITELLM_PROVIDER"):
        if env_provider.strip():
            config.llm.provider = env_provider
    if env_model_llm := os.environ.get("LITELLM_MODEL"):
        if env_model_llm.strip():
            config.llm.model = env_model_llm
    if env_key := os.environ.get("LITELLM_API_KEY"):
        if env_key.strip():
            config.llm.api_key = env_key
    if env_url := os.environ.get("LITELLM_BASE_URL"):
        if env_url.strip():
            config.llm.base_url = env_url

    # Resolve memory dir and derive storage paths
    memory_dir = resolve_memory_dir(config.storage.memory_dir, project_dir)
    if config.storage.chroma_path is None:
        config.storage.chroma_path = str(memory_dir / "chroma")
    if config.storage.graph_path is None:
        config.storage.graph_path = str(memory_dir / "graph.json")
    if config.storage.registry_path is None:
        config.storage.registry_path = str(memory_dir / "registry.db")

    return config, project_dir, memory_dir

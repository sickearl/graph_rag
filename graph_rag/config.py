"""Configuration loader with layered resolution and memory directory fallback.

Config layers (lowest → highest priority, deep-merged):
    1. Built-in defaults (Pydantic model defaults)
    2. User-level config (~/.config/graph-rag/config.yaml or %APPDATA%/graph-rag/config.yaml)
    3. Repo-level config (config.yaml found by walking up from cwd)
    4. Explicit config (--config <path> or GRAPH_RAG_CONFIG env var; replaces layer 3)
    5. .env file (loaded via python-dotenv from cwd; shell env vars take precedence)
    6. Env vars (MEMORY_DIR, EMBEDDING_*, LITELLM_*, GRAPH_RAG_CONFIG)
    7. CLI args (handled by caller)
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Optional

import yaml
from dotenv import find_dotenv, load_dotenv
from pydantic import BaseModel, Field


class LLMConfig(BaseModel):
    provider: str = "ollama"
    model: str = "llama3.1"
    base_url: Optional[str] = "http://localhost:11434"
    api_key: Optional[str] = None
    timeout: int = 300
    suppress_debug_info: bool = True


class EmbeddingConfig(BaseModel):
    provider: str = "sentence-transformers"
    model: str = "all-MiniLM-L6-v2"
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    dimensions: Optional[int] = None


class StorageConfig(BaseModel):
    memory_dir: Optional[str] = None
    chroma_path: Optional[str] = None
    graph_path: Optional[str] = None
    registry_path: Optional[str] = None
    annotations_path: Optional[str] = None
    failed_chunks_path: Optional[str] = None


class ChunkingConfig(BaseModel):
    strategy: str = "heading"
    max_chunk_tokens: int = 512
    overlap_tokens: int = 64


class RetrievalConfig(BaseModel):
    top_k: int = 20
    final_k: int = 5
    graph_expansion_depth: int = 2
    reranker: str = "bm25"


class ExtractionConfig(BaseModel):
    enabled: bool = True
    fail_gracefully: bool = True
    max_retries: int = 3
    retry_base_delay: float = 2.0
    rate_limit_delay: float = 0.0


class AnnotationConfig(BaseModel):
    relink_threshold: float = 0.85


class HttpConfig(BaseModel):
    enabled: bool = True
    host: str = "127.0.0.1"
    port: int = 8765


class McpConfig(BaseModel):
    stdio: bool = True
    http: HttpConfig = HttpConfig()
    server_description: Optional[str] = None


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
    extraction: ExtractionConfig = ExtractionConfig()
    annotations: AnnotationConfig = AnnotationConfig()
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


def get_user_config_dir() -> Path:
    """Return the user-level config directory for graph-rag.

    Cross-platform:
    - Windows: %APPDATA%/graph-rag/
    - Linux/macOS: ~/.config/graph-rag/ (respects XDG_CONFIG_HOME)
    """
    xdg = os.environ.get("XDG_CONFIG_HOME")
    if xdg:
        return Path(xdg) / "graph-rag"

    if os.name == "nt":
        appdata = os.environ.get("APPDATA")
        if appdata:
            return Path(appdata) / "graph-rag"
        return Path.home() / "AppData" / "Roaming" / "graph-rag"

    return Path.home() / ".config" / "graph-rag"


def _find_repo_config_dir(start: Optional[Path] = None) -> Optional[Path]:
    """Return the project root directory (where config.yaml lives), or None.

    Walks up from start (or cwd) looking for config.yaml or pyproject.toml.
    """
    current = (start or Path.cwd()).resolve()
    for candidate in [current, *current.parents]:
        if (candidate / "config.yaml").exists():
            return candidate
    # Fall back to pyproject.toml only if no config.yaml found anywhere
    current = (start or Path.cwd()).resolve()
    for candidate in [current, *current.parents]:
        if (candidate / "pyproject.toml").exists():
            return candidate
    return None


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base.

    - Nested dicts are merged recursively.
    - Lists and scalars are replaced entirely (not concatenated).
    - Returns a new dict; inputs are not mutated.
    """
    result = copy.deepcopy(base)
    for key, val in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(val, dict):
            result[key] = _deep_merge(result[key], val)
        else:
            result[key] = copy.deepcopy(val)
    return result


def find_config_files(explicit: Optional[str | Path] = None) -> list[Path]:
    """Return ordered list of config file paths to load and merge.

    Order (lowest → highest priority):
    1. User-level config (~/.config/graph-rag/config.yaml or %APPDATA%)
    2. Explicit config (from --config arg or GRAPH_RAG_CONFIG env var),
       OR repo-level config (config.yaml found by walking up from cwd)

    Only existing files are returned. If explicit is given, it replaces
    the repo-level config (does not merge both).
    """
    files: list[Path] = []

    # Layer 1: user-level config
    user_cfg = get_user_config_dir() / "config.yaml"
    if user_cfg.exists():
        files.append(user_cfg)

    # Layer 2: explicit OR repo-level (explicit replaces repo-level)
    env_explicit = os.environ.get("GRAPH_RAG_CONFIG")
    explicit_path = explicit or env_explicit
    if explicit_path:
        p = Path(os.path.expandvars(str(explicit_path))).expanduser()
        if p.exists():
            files.append(p)
    else:
        repo_dir = _find_repo_config_dir()
        if repo_dir:
            repo_cfg = repo_dir / "config.yaml"
            if repo_cfg.exists():
                files.append(repo_cfg)

    return files


def load_config(config_path: Optional[str | Path] = None) -> tuple[AppConfig, Path, Path]:
    """Load configuration from layered YAML files and env overrides.

    Args:
        config_path: Explicit path to a config file. If given, this replaces
            the repo-level config (user-level config is still merged underneath).
            If None, GRAPH_RAG_CONFIG env var is checked, then repo-level
            config.yaml is auto-discovered.

    Returns:
        Tuple of (config, resolved_project_dir, resolved_memory_dir).

    The project_dir is the directory of the highest-priority config file
    that was loaded (explicit > repo > user), or cwd if no config file found.
    """
    config_files = find_config_files(config_path)

    merged_raw: dict[str, Any] = {}
    loaded_from_dir: Optional[Path] = None

    for cfg_path in config_files:
        with open(cfg_path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        merged_raw = _deep_merge(merged_raw, raw)
        loaded_from_dir = cfg_path.parent

    config = AppConfig(**merged_raw)

    # Determine project_dir: dir of highest-priority config file, or cwd
    if loaded_from_dir:
        project_dir = loaded_from_dir.resolve()
    else:
        project_dir = Path.cwd().resolve()

    # Load .env from cwd upward (deploy folder). override=False so
    # shell env vars take precedence over .env file values.
    env_path = find_dotenv(usecwd=True)
    if env_path:
        load_dotenv(dotenv_path=env_path, override=False)

    # Env overrides (highest priority after CLI)
    if env_mem := os.environ.get("MEMORY_DIR"):
        if env_mem.strip():
            config.storage.memory_dir = env_mem
    if env_model := os.environ.get("EMBEDDING_MODEL"):
        if env_model.strip():
            config.embedding.model = env_model
    if env_emb_provider := os.environ.get("EMBEDDING_PROVIDER"):
        if env_emb_provider.strip():
            config.embedding.provider = env_emb_provider
    if env_emb_key := os.environ.get("EMBEDDING_API_KEY"):
        if env_emb_key.strip():
            config.embedding.api_key = env_emb_key
    if env_emb_url := os.environ.get("EMBEDDING_BASE_URL"):
        if env_emb_url.strip():
            config.embedding.base_url = env_emb_url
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
    if config.storage.annotations_path is None:
        config.storage.annotations_path = str(memory_dir / "annotations.json")
    if config.storage.failed_chunks_path is None:
        config.storage.failed_chunks_path = str(memory_dir / "failed_chunks.json")

    return config, project_dir, memory_dir

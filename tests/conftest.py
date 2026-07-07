"""Shared test fixtures for graph-rag tests."""

import tempfile
from pathlib import Path

import pytest

from graph_rag.ingest.chunker import StructureAwareChunker
from graph_rag.ingest.entity_extractor import EntityExtractor
from graph_rag.models import Chunk, DocNode
from graph_rag.store.graph_store import GraphStore
from graph_rag.store.registry import Registry
from graph_rag.store.vector_store import VectorStore


SAMPLE_MARKDOWN = """# Sample documentation for ingestion testing

## Authentication

This section covers authentication strategies.

### OIDC Configuration

OpenID Connect (OIDC) is configured via the `AddAuthentication` method in
`Startup.cs`. You must register the authority and client id.

```csharp
services.AddAuthentication()
    .AddOpenIdConnect(options =>
    {
        options.Authority = "https://login.example.com";
        options.ClientId = "my-client-id";
    });
```

See [JWT validation](#jwt-validation) for token verification details.

### JWT Validation

JSON Web Tokens are validated using the `JwtBearer` handler. Configure the
audience and signing key in `appsettings.json`.

For more on deployment, see [Deployment](deployment.md).

## Authorization

Authorization policies can be applied at the controller or action level using
the `[Authorize]` attribute.
"""

SAMPLE_PYTHON = '''"""Sample module for docstring extraction."""

import os


def configure_app(config_path: str) -> None:
    """Configure the application from a YAML file.

    Args:
        config_path: Path to the config file.
    """
    pass


class AuthService:
    """Handles authentication and authorization.

    This service manages JWT token validation and OIDC flows.
    """

    def validate_token(self, token: str) -> bool:
        """Validate a JWT token.

        Args:
            token: The JWT token string.

        Returns:
            True if the token is valid.
        """
        return True
'''

MOCK_LLM_RESPONSE = """```json
{
  "entities": [
    {"name": "OIDC", "type": "protocol", "description": "OpenID Connect authentication"},
    {"name": "JWT", "type": "concept", "description": "JSON Web Token"},
    {"name": "Authorization", "type": "concept", "description": "Access control policies"}
  ],
  "relations": [
    {"source": "OIDC", "target": "JWT", "type": "uses"}
  ]
}
```"""


def mock_llm_callable(system_prompt: str, user_prompt: str) -> str:
    """Mock LLM that returns canned entities for testing."""
    return MOCK_LLM_RESPONSE


@pytest.fixture
def tmp_dir():
    """Provide a temporary directory that is cleaned up after the test.

    On Windows, ChromaDB may hold file locks. We retry cleanup and
    force garbage collection before removing the directory.
    """
    import gc
    import shutil
    import time

    d = tempfile.mkdtemp()
    yield Path(d)

    gc.collect()
    for attempt in range(3):
        try:
            shutil.rmtree(d, ignore_errors=False)
            break
        except PermissionError:
            time.sleep(0.2)
            gc.collect()
    else:
        shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def sample_markdown_path(tmp_dir):
    """Write sample markdown to a temp file and return its path."""
    p = tmp_dir / "sample.md"
    p.write_text(SAMPLE_MARKDOWN, encoding="utf-8")
    return p


@pytest.fixture
def sample_python_path(tmp_dir):
    """Write sample Python to a temp file and return its path."""
    p = tmp_dir / "sample.py"
    p.write_text(SAMPLE_PYTHON, encoding="utf-8")
    return p


@pytest.fixture
def text_path(tmp_dir):
    """Write plain text to a temp file and return its path."""
    p = tmp_dir / "notes.txt"
    p.write_text("This is a plain text document.\nIt has multiple lines.\n", encoding="utf-8")
    return p


@pytest.fixture
def graph_store(tmp_dir):
    """Provide a GraphStore backed by a temp file."""
    return GraphStore(str(tmp_dir / "graph.json"))


@pytest.fixture
def vector_store(tmp_dir):
    """Provide a VectorStore backed by a temp directory.

    Closes the client on teardown to release Windows file locks.
    """
    vs = VectorStore(str(tmp_dir / "chroma"))
    yield vs
    vs.close()


@pytest.fixture
def registry(tmp_dir):
    """Provide a Registry backed by a temp SQLite file."""
    reg = Registry(str(tmp_dir / "registry.db"))
    yield reg
    reg.close()


@pytest.fixture
def chunker():
    """Provide a StructureAwareChunker with default settings."""
    return StructureAwareChunker(max_chunk_tokens=512, overlap_tokens=64)


@pytest.fixture
def entity_extractor(graph_store):
    """Provide an EntityExtractor with a mock LLM."""
    return EntityExtractor(graph_store, llm_callable=mock_llm_callable)


@pytest.fixture
def sample_doc(sample_markdown_path):
    """Parse the sample markdown into a DocNode."""
    from graph_rag.ingest.markdown_parser import parse_markdown
    return parse_markdown(str(sample_markdown_path), sample_markdown_path.read_text(encoding="utf-8"))


@pytest.fixture
def sample_chunks(sample_doc, chunker):
    """Chunk the sample doc."""
    return chunker.chunk(sample_doc)

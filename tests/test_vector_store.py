"""Tests for vector_store.py: ChromaDB wrapper and embedding backends."""

from unittest.mock import MagicMock, patch

from graph_rag.models import Chunk
from graph_rag.store.vector_store import (
    LocalEmbeddingBackend,
    LiteLLMEmbeddingBackend,
    VectorStore,
    create_embedding_backend,
)


class TestVectorStore:
    """Tests for VectorStore."""

    def test_add_and_count(self, vector_store):
        #region Arrange
        c1 = Chunk.create("d1", "test.md", ["A"], "content one", 1, 5)
        c2 = Chunk.create("d1", "test.md", ["B"], "content two", 6, 10)
        #endregion

        #region Act
        vector_store.add_chunks([c1, c2])
        #endregion

        #region Assert
        assert vector_store.count() == 2
        #endregion

    def test_query_returns_relevant_results(self, vector_store):
        #region Arrange
        c1 = Chunk.create("d1", "test.md", ["Auth", "OIDC"],
                          "How to configure OIDC authentication", 1, 5)
        c2 = Chunk.create("d1", "test.md", ["Deploy"],
                          "Docker deployment instructions", 6, 10)
        vector_store.add_chunks([c1, c2])
        #endregion

        #region Act
        results = vector_store.query("how to configure OIDC", top_k=2)
        #endregion

        #region Assert
        assert len(results) >= 1
        assert results[0]["chunk_id"] == c1.chunk_id
        assert results[0]["score"] > results[1]["score"]
        #endregion

    def test_get_by_ids(self, vector_store):
        #region Arrange
        c1 = Chunk.create("d1", "test.md", ["A"], "content one", 1, 5)
        vector_store.add_chunks([c1])
        #endregion

        #region Act
        results = vector_store.get_by_ids([c1.chunk_id])
        #endregion

        #region Assert
        assert len(results) == 1
        assert results[0]["chunk_id"] == c1.chunk_id
        assert results[0]["content"] == "content one"
        #endregion

    def test_delete_by_doc(self, vector_store):
        #region Arrange
        c1 = Chunk.create("d1", "test.md", ["A"], "content one", 1, 5)
        c2 = Chunk.create("d2", "other.md", ["B"], "content two", 1, 5)
        vector_store.add_chunks([c1, c2])
        #endregion

        #region Act
        deleted = vector_store.delete_by_doc("d1")
        #endregion

        #region Assert
        assert deleted == 1
        assert vector_store.count() == 1
        #endregion

    def test_clear_removes_all(self, vector_store):
        #region Arrange
        c1 = Chunk.create("d1", "test.md", ["A"], "content one", 1, 5)
        vector_store.add_chunks([c1])
        #endregion

        #region Act
        vector_store.clear()
        #endregion

        #region Assert
        assert vector_store.count() == 0
        #endregion

    def test_upsert_replaces_existing(self, vector_store):
        #region Arrange
        c1 = Chunk.create("d1", "test.md", ["A"], "original content", 1, 5)
        vector_store.add_chunks([c1])
        c1_updated = Chunk.create("d1", "test.md", ["A"], "updated content", 1, 5)
        #endregion

        #region Act
        vector_store.add_chunks([c1_updated])
        #endregion

        #region Assert
        assert vector_store.count() == 1
        results = vector_store.get_by_ids([c1_updated.chunk_id])
        assert results[0]["content"] == "updated content"
        #endregion


class TestEmbeddingBackendFactory:
    """Tests for create_embedding_backend() factory."""

    def test_local_provider_creates_local_backend(self):
        #region Arrange
        #endregion

        #region Act
        backend = create_embedding_backend(
            provider="sentence-transformers",
            model="all-MiniLM-L6-v2",
        )
        #endregion

        #region Assert
        assert isinstance(backend, LocalEmbeddingBackend)
        #endregion

    def test_local_alias_creates_local_backend(self):
        #region Arrange
        #endregion

        #region Act
        backend = create_embedding_backend(provider="local", model="test-model")
        #endregion

        #region Assert
        assert isinstance(backend, LocalEmbeddingBackend)
        #endregion

    def test_remote_provider_creates_litellm_backend(self):
        #region Arrange
        #endregion

        #region Act
        backend = create_embedding_backend(
            provider="openai",
            model="text-embedding-3-small",
            api_key="sk-test",
        )
        #endregion

        #region Assert
        assert isinstance(backend, LiteLLMEmbeddingBackend)
        #endregion


class TestLocalEmbeddingBackend:
    """Tests for the local sentence-transformers backend."""

    def test_embed_returns_vectors(self):
        #region Arrange
        backend = LocalEmbeddingBackend("all-MiniLM-L6-v2")
        #endregion

        #region Act
        result = backend.embed(["hello world", "test text"])
        #endregion

        #region Assert
        assert len(result) == 2
        assert len(result[0]) > 0
        assert all(isinstance(v, float) for v in result[0])
        #endregion


class TestLiteLLMEmbeddingBackend:
    """Tests for the remote litellm embedding backend."""

    def test_embed_calls_litellm_with_provider_prefix(self):
        #region Arrange
        texts = ["hello", "world"]
        fake_response_1 = MagicMock()
        fake_response_1.data = [{"embedding": [0.1, 0.2, 0.3]}]
        fake_response_2 = MagicMock()
        fake_response_2.data = [{"embedding": [0.4, 0.5, 0.6]}]
        #endregion

        #region Act
        with patch("litellm.embedding", side_effect=[fake_response_1, fake_response_2]) as mock_fn:
            backend = LiteLLMEmbeddingBackend(
                provider="openai",
                model="text-embedding-3-small",
                api_key="sk-test",
                dimensions=1536,
            )
            result = backend.embed(texts)
        #endregion

        #region Assert
        assert len(result) == 2
        assert result[0] == [0.1, 0.2, 0.3]
        assert result[1] == [0.4, 0.5, 0.6]
        assert mock_fn.call_count == 2
        first_call_kwargs = mock_fn.call_args_list[0].kwargs
        assert first_call_kwargs["model"] == "openai/text-embedding-3-small"
        assert first_call_kwargs["api_key"] == "sk-test"
        assert first_call_kwargs["dimensions"] == 1536
        #endregion

    def test_embed_passes_base_url(self):
        #region Arrange
        fake_response = MagicMock()
        fake_response.data = [{"embedding": [0.1, 0.2]}]
        #endregion

        #region Act
        with patch("litellm.embedding", return_value=fake_response) as mock_fn:
            backend = LiteLLMEmbeddingBackend(
                provider="azure",
                model="text-embedding-3-small",
                api_key="sk-test",
                base_url="https://my-instance.openai.azure.com",
            )
            backend.embed(["test"])
        #endregion

        #region Assert
        call_kwargs = mock_fn.call_args.kwargs
        assert call_kwargs["api_base"] == "https://my-instance.openai.azure.com"
        #endregion

    def test_embed_without_dimensions(self):
        #region Arrange
        fake_response = MagicMock()
        fake_response.data = [{"embedding": [0.1, 0.2]}]
        #endregion

        #region Act
        with patch("litellm.embedding", return_value=fake_response) as mock_fn:
            backend = LiteLLMEmbeddingBackend(
                provider="openai",
                model="text-embedding-3-small",
            )
            backend.embed(["test"])
        #endregion

        #region Assert
        call_kwargs = mock_fn.call_args.kwargs
        assert "dimensions" not in call_kwargs
        #endregion


class TestVectorStoreWithMockBackend:
    """Tests VectorStore with an injected mock embedding backend."""

    def test_add_and_query_with_mock_backend(self, tmp_dir):
        #region Arrange
        mock_backend = MagicMock()
        mock_backend.embed.return_value = [[0.1, 0.2, 0.3]]

        vs = VectorStore(
            str(tmp_dir / "chroma"),
            embedding_backend=mock_backend,
        )
        c1 = Chunk.create("d1", "test.md", ["A"], "content one", 1, 5)
        #endregion

        #region Act
        vs.add_chunks([c1])
        vs.query("test query", top_k=1)
        #endregion

        #region Assert
        assert mock_backend.embed.call_count == 2
        first_call = mock_backend.embed.call_args_list[0]
        assert first_call.args[0] == ["content one"]
        second_call = mock_backend.embed.call_args_list[1]
        assert second_call.args[0] == ["test query"]
        #endregion

        #region Cleanup
        vs.close()
        #endregion

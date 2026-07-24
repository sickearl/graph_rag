"""Tests for entity_extractor.py: LLM-based entity and relation extraction."""

import json

from graph_rag.ingest.entity_extractor import (
    EntityExtractor,
    _is_transient_error,
    _parse_llm_response,
)
from graph_rag.models import Chunk


class TestParseLlmResponse:
    """Tests for _parse_llm_response()."""

    def test_parses_valid_json(self):
        #region Arrange
        response = json.dumps({
            "entities": [
                {"name": "OIDC", "type": "protocol", "description": "Auth protocol"}
            ],
            "relations": [
                {"source": "OIDC", "target": "JWT", "type": "uses"}
            ]
        })
        #endregion

        #region Act
        entities, relations = _parse_llm_response(response)
        #endregion

        #region Assert
        assert len(entities) == 1
        assert entities[0].name == "OIDC"
        assert entities[0].type == "protocol"
        assert len(relations) == 1
        assert relations[0].source == "OIDC"
        assert relations[0].target == "JWT"
        #endregion

    def test_strips_markdown_code_fences(self):
        #region Arrange
        response = "```json\n" + json.dumps({
            "entities": [{"name": "Test", "type": "concept", "description": "desc"}],
            "relations": []
        }) + "\n```"
        #endregion

        #region Act
        entities, relations = _parse_llm_response(response)
        #endregion

        #region Assert
        assert len(entities) == 1
        assert entities[0].name == "Test"
        #endregion

    def test_returns_empty_on_invalid_json(self):
        #region Arrange
        response = "This is not JSON at all"
        #endregion

        #region Act
        entities, relations = _parse_llm_response(response)
        #endregion

        #region Assert
        assert entities == []
        assert relations == []
        #endregion

    def test_skips_entities_without_name(self):
        #region Arrange
        response = json.dumps({
            "entities": [
                {"name": "", "type": "concept", "description": "no name"},
                {"name": "Valid", "type": "concept", "description": "has name"}
            ],
            "relations": []
        })
        #endregion

        #region Act
        entities, relations = _parse_llm_response(response)
        #endregion

        #region Assert
        assert len(entities) == 1
        assert entities[0].name == "Valid"
        #endregion


class TestEntityExtractor:
    """Tests for EntityExtractor with mock LLM."""

    def test_extracts_entities_from_chunk(self, graph_store, entity_extractor):
        #region Arrange
        chunk = Chunk.create("d1", "test.md", ["Auth", "OIDC"],
                             "OIDC uses JWT for tokens", 1, 5)
        graph_store.add_chunk(chunk)
        #endregion

        #region Act
        entities, relations = entity_extractor.extract_from_chunk(chunk)
        #endregion

        #region Assert
        assert len(entities) == 3  # OIDC, JWT, Authorization
        assert len(relations) == 1
        assert graph_store.entity_count() == 3
        #endregion

    def test_adds_mention_edges(self, graph_store, entity_extractor):
        #region Arrange
        chunk = Chunk.create("d1", "test.md", ["Auth"],
                             "OIDC and JWT mentioned here", 1, 5)
        graph_store.add_chunk(chunk)
        #endregion

        #region Act
        entity_extractor.extract_from_chunk(chunk)
        #endregion

        #region Assert
        oidc_chunks = graph_store.get_chunks_for_entity("OIDC")
        assert chunk.chunk_id in oidc_chunks
        jwt_chunks = graph_store.get_chunks_for_entity("JWT")
        assert chunk.chunk_id in jwt_chunks
        #endregion

    def test_merges_entities_across_chunks(self, graph_store, entity_extractor):
        #region Arrange
        c1 = Chunk.create("d1", "test.md", ["A"], "OIDC content", 1, 5)
        c2 = Chunk.create("d1", "test.md", ["B"], "More OIDC content", 6, 10)
        graph_store.add_chunks([c1, c2])
        #endregion

        #region Act
        entity_extractor.extract_from_chunks([c1, c2])
        node = graph_store.get_node("OIDC")
        #endregion

        #region Assert
        assert node is not None
        assert c1.chunk_id in node.get("source_chunks", [])
        assert c2.chunk_id in node.get("source_chunks", [])
        #endregion


class TestIsTransientError:
    """Tests for _is_transient_error()."""

    def test_timeout_is_transient(self):
        #region Arrange
        class FakeTimeout(Exception):
            pass
        err = FakeTimeout("Connection timed out")
        #endregion

        #region Act
        result = _is_transient_error(err)
        #endregion

        #region Assert
        assert result is True
        #endregion

    def test_connection_reset_is_transient(self):
        #region Arrange
        err = Exception("peer closed connection without sending complete message body")
        #endregion

        #region Act
        result = _is_transient_error(err)
        #endregion

        #region Assert
        assert result is True
        #endregion

    def test_5xx_is_transient(self):
        #region Arrange
        err = Exception("503 service unavailable")
        #endregion

        #region Act
        result = _is_transient_error(err)
        #endregion

        #region Assert
        assert result is True
        #endregion

    def test_auth_error_is_not_transient(self):
        #region Arrange
        err = Exception("401 unauthorized - invalid api key")
        #endregion

        #region Act
        result = _is_transient_error(err)
        #endregion

        #region Assert
        assert result is False
        #endregion

    def test_generic_error_is_not_transient(self):
        #region Arrange
        err = ValueError("something went wrong")
        #endregion

        #region Act
        result = _is_transient_error(err)
        #endregion

        #region Assert
        assert result is False
        #endregion


class TestRetryOnTransient:
    """Tests for _call_llm retry behavior with transient errors."""

    def test_retries_on_transient_then_succeeds(self, graph_store):
        #region Arrange
        call_count = {"n": 0}

        def flaky_callable(system_prompt: str, user_prompt: str) -> str:
            call_count["n"] += 1
            if call_count["n"] < 3:
                raise Exception("peer closed connection without sending complete message body")
            from tests.conftest import MOCK_LLM_RESPONSE
            return MOCK_LLM_RESPONSE

        extractor = EntityExtractor(
            graph_store,
            llm_callable=flaky_callable,
            max_retries=3,
            retry_base_delay=0.01,
        )
        #endregion

        #region Act
        response = extractor._call_llm("sys", "usr")
        #endregion

        #region Assert
        assert call_count["n"] == 3
        assert "OIDC" in response
        #endregion

    def test_raises_after_max_retries_on_transient(self, graph_store):
        #region Arrange
        call_count = {"n": 0}

        def always_fails(system_prompt: str, user_prompt: str) -> str:
            call_count["n"] += 1
            raise Exception("connection reset by peer")

        extractor = EntityExtractor(
            graph_store,
            llm_callable=always_fails,
            max_retries=2,
            retry_base_delay=0.01,
        )
        #endregion

        #region Act
        raised = False
        try:
            extractor._call_llm("sys", "usr")
        except Exception as e:
            raised = True
            assert "connection reset" in str(e)
        #endregion

        #region Assert
        assert raised is True
        assert call_count["n"] == 3  # initial + 2 retries
        #endregion

    def test_no_retry_on_non_transient(self, graph_store):
        #region Arrange
        call_count = {"n": 0}

        def auth_failure(system_prompt: str, user_prompt: str) -> str:
            call_count["n"] += 1
            raise Exception("401 unauthorized - invalid api key")

        extractor = EntityExtractor(
            graph_store,
            llm_callable=auth_failure,
            max_retries=3,
            retry_base_delay=0.01,
        )
        #endregion

        #region Act
        raised = False
        try:
            extractor._call_llm("sys", "usr")
        except Exception as e:
            raised = True
            assert "401" in str(e)
        #endregion

        #region Assert
        assert raised is True
        assert call_count["n"] == 1  # no retries
        #endregion


class TestPerChunkFaultTolerance:
    """Tests for extract_from_chunks per-chunk fault tolerance."""

    def test_continues_on_chunk_failure(self, graph_store):
        #region Arrange
        c0 = Chunk.create("d1", "test.md", ["A"], "OIDC content", 1, 5)
        c1 = Chunk.create("d1", "test.md", ["B"], "JWT content", 6, 10)
        c2 = Chunk.create("d1", "test.md", ["C"], "Auth content", 11, 15)
        graph_store.add_chunks([c0, c1, c2])

        call_count = {"n": 0}

        def fails_on_second(system_prompt: str, user_prompt: str) -> str:
            call_count["n"] += 1
            if call_count["n"] == 2:
                raise Exception("peer closed connection")
            from tests.conftest import MOCK_LLM_RESPONSE
            return MOCK_LLM_RESPONSE

        extractor = EntityExtractor(
            graph_store,
            llm_callable=fails_on_second,
            max_retries=0,
            retry_base_delay=0.01,
        )
        #endregion

        #region Act
        total_ent, total_rel, failed = extractor.extract_from_chunks([c0, c1, c2])
        #endregion

        #region Assert
        assert call_count["n"] == 3
        assert len(failed) == 1
        assert c1.chunk_id in failed
        assert total_ent > 0
        assert total_rel > 0
        #endregion

    def test_returns_empty_failed_list_on_full_success(self, graph_store):
        #region Arrange
        c0 = Chunk.create("d1", "test.md", ["A"], "OIDC content", 1, 5)
        c1 = Chunk.create("d1", "test.md", ["B"], "JWT content", 6, 10)
        graph_store.add_chunks([c0, c1])
        from tests.conftest import mock_llm_callable
        extractor = EntityExtractor(
            graph_store,
            llm_callable=mock_llm_callable,
            max_retries=0,
        )
        #endregion

        #region Act
        total_ent, total_rel, failed = extractor.extract_from_chunks([c0, c1])
        #endregion

        #region Assert
        assert failed == []
        assert total_ent > 0
        #endregion

    def test_all_chunks_failed_returns_empty_counts(self, graph_store):
        #region Arrange
        c0 = Chunk.create("d1", "test.md", ["A"], "OIDC content", 1, 5)
        c1 = Chunk.create("d1", "test.md", ["B"], "JWT content", 6, 10)
        graph_store.add_chunks([c0, c1])

        def always_fails(system_prompt: str, user_prompt: str) -> str:
            raise Exception("connection reset by peer")

        extractor = EntityExtractor(
            graph_store,
            llm_callable=always_fails,
            max_retries=0,
            retry_base_delay=0.01,
        )
        #endregion

        #region Act
        total_ent, total_rel, failed = extractor.extract_from_chunks([c0, c1])
        #endregion

        #region Assert
        assert total_ent == 0
        assert total_rel == 0
        assert len(failed) == 2
        assert c0.chunk_id in failed
        assert c1.chunk_id in failed
        #endregion

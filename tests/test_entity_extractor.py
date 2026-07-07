"""Tests for entity_extractor.py: LLM-based entity and relation extraction."""

import json

from graph_rag.ingest.entity_extractor import EntityExtractor, _parse_llm_response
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

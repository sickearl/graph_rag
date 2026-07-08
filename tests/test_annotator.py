"""Tests for Annotator: LLM-assisted annotation interpretation."""

from graph_rag.ingest.annotator import Annotator, _parse_annotation_response
from graph_rag.models import Entity
from graph_rag.store.graph_store import GraphStore


MOCK_ANNOTATION_RESPONSE = """```json
{
  "entities": [
    {"name": "Port 8766", "type": "config", "description": "Production port for RDNet"},
    {"name": "Production", "type": "concept", "description": "Production environment"}
  ],
  "relations": [
    {"source": "RDNet Server", "target": "Port 8766", "type": "configures"}
  ],
  "target_entities": ["RDNet Server"]
}
```"""


def mock_annotator_llm(system_prompt: str, user_prompt: str) -> str:
    return MOCK_ANNOTATION_RESPONSE


class TestParseAnnotationResponse:
    """Tests for _parse_annotation_response."""

    def test_parses_valid_json(self):
        #region Arrange
        response = '{"entities": [{"name": "Foo", "type": "concept", "description": "bar"}], "relations": [{"source": "Foo", "target": "Bar", "type": "uses"}], "target_entities": ["Foo"]}'
        #endregion

        #region Act
        entities, relations, targets = _parse_annotation_response(response)
        #endregion

        #region Assert
        assert len(entities) == 1
        assert entities[0].name == "Foo"
        assert entities[0].type == "concept"
        assert entities[0].description == "bar"
        assert len(relations) == 1
        assert relations[0].source == "Foo"
        assert relations[0].target == "Bar"
        assert relations[0].type == "uses"
        assert targets == ["Foo"]
        #endregion

    def test_parses_fenced_json(self):
        #region Arrange
        response = '```json\n{"entities": [], "relations": [], "target_entities": ["X"]}\n```'
        #endregion

        #region Act
        entities, relations, targets = _parse_annotation_response(response)
        #endregion

        #region Assert
        assert len(entities) == 0
        assert len(relations) == 0
        assert targets == ["X"]
        #endregion

    def test_returns_empty_on_invalid_json(self):
        #region Arrange
        response = "not json at all"
        #endregion

        #region Act
        entities, relations, targets = _parse_annotation_response(response)
        #endregion

        #region Assert
        assert len(entities) == 0
        assert len(relations) == 0
        assert len(targets) == 0
        #endregion

    def test_skips_empty_entity_names(self):
        #region Arrange
        response = '{"entities": [{"name": "", "type": "concept"}], "relations": [], "target_entities": []}'
        #endregion

        #region Act
        entities, relations, targets = _parse_annotation_response(response)
        #endregion

        #region Assert
        assert len(entities) == 0
        #endregion

    def test_skips_empty_relation_endpoints(self):
        #region Arrange
        response = '{"entities": [], "relations": [{"source": "", "target": "Bar", "type": "uses"}], "target_entities": []}'
        #endregion

        #region Act
        entities, relations, targets = _parse_annotation_response(response)
        #endregion

        #region Assert
        assert len(relations) == 0
        #endregion

    def test_strips_whitespace_in_target_entities(self):
        #region Arrange
        response = '{"entities": [], "relations": [], "target_entities": ["  Spaced  ", "", "Normal"]}'
        #endregion

        #region Act
        entities, relations, targets = _parse_annotation_response(response)
        #endregion

        #region Assert
        assert targets == ["Spaced", "Normal"]
        #endregion


class TestAnnotator:
    """Tests for the Annotator class."""

    def test_interpret_with_mock_llm(self, tmp_dir):
        #region Arrange
        graph = GraphStore(str(tmp_dir / "graph.json"))
        graph.add_entity(Entity(name="RDNet Server", type="component", description="The server"))
        annotator = Annotator(graph, llm_callable=mock_annotator_llm)
        #endregion

        #region Act
        entities, relations, targets = annotator.interpret(
            text="Must use port 8766 in production",
            about="RDNet Server",
        )
        #endregion

        #region Assert
        assert len(entities) == 2
        names = {e.name for e in entities}
        assert "Port 8766" in names
        assert "Production" in names
        assert len(relations) == 1
        assert relations[0].source == "RDNet Server"
        assert relations[0].target == "Port 8766"
        assert relations[0].type == "configures"
        assert targets == ["RDNet Server"]
        #endregion

    def test_interpret_with_explicit_targets_skips_llm(self, tmp_dir):
        #region Arrange
        graph = GraphStore(str(tmp_dir / "graph.json"))
        call_count = 0

        def counting_llm(system_prompt: str, user_prompt: str) -> str:
            nonlocal call_count
            call_count += 1
            return '{"entities": [], "relations": [], "target_entities": []}'

        annotator = Annotator(graph, llm_callable=counting_llm)
        #endregion

        #region Act
        entities, relations, targets = annotator.interpret(
            text="Some annotation",
            about="Some entity",
            explicit_targets=["EntityA", "EntityB"],
        )
        #endregion

        #region Assert
        assert len(entities) == 0
        assert len(relations) == 0
        assert targets == ["EntityA", "EntityB"]
        assert call_count == 0
        #endregion

    def test_interpret_with_no_existing_entities(self, tmp_dir):
        #region Arrange
        graph = GraphStore(str(tmp_dir / "graph.json"))
        annotator = Annotator(graph, llm_callable=mock_annotator_llm)
        #endregion

        #region Act
        entities, relations, targets = annotator.interpret(
            text="Test annotation",
            about="Test",
        )
        #endregion

        #region Assert
        assert len(entities) == 2
        assert targets == ["RDNet Server"]
        #endregion

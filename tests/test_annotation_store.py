"""Tests for AnnotationStore: JSON-backed annotation persistence."""

import json

from graph_rag.models import Annotation, Entity, Relation
from graph_rag.store.annotation_store import AnnotationStore


class TestAnnotationStore:
    """Tests for AnnotationStore CRUD and persistence."""

    def test_add_and_get_annotation(self, tmp_dir):
        #region Arrange
        store = AnnotationStore(str(tmp_dir / "annotations.json"))
        ann = Annotation.create(
            text="Must use port 8766",
            about="RDNet Server",
            author="user",
            target_entities=["RDNet Server"],
        )
        #endregion

        #region Act
        store.add(ann)
        result = store.get(ann.annotation_id)
        #endregion

        #region Assert
        assert result is not None
        assert result.text == "Must use port 8766"
        assert result.about == "RDNet Server"
        assert result.author == "user"
        assert result.target_entities == ["RDNet Server"]
        assert result.status == "active"
        #endregion

    def test_list_all_annotations(self, tmp_dir):
        #region Arrange
        store = AnnotationStore(str(tmp_dir / "annotations.json"))
        ann1 = Annotation.create(text="Note 1", about="Entity A")
        ann2 = Annotation.create(text="Note 2", about="Entity B")
        store.add(ann1)
        store.add(ann2)
        #endregion

        #region Act
        result = store.list_all()
        #endregion

        #region Assert
        assert len(result) == 2
        texts = {a.text for a in result}
        assert texts == {"Note 1", "Note 2"}
        #endregion

    def test_list_all_with_status_filter(self, tmp_dir):
        #region Arrange
        store = AnnotationStore(str(tmp_dir / "annotations.json"))
        ann1 = Annotation.create(text="Active note", about="Entity A")
        ann2 = Annotation.create(text="Stale note", about="Entity B")
        store.add(ann1)
        store.add(ann2)
        store.update_status(ann2.annotation_id, "stale")
        #endregion

        #region Act
        active = store.list_all(status="active")
        stale = store.list_all(status="stale")
        #endregion

        #region Assert
        assert len(active) == 1
        assert active[0].text == "Active note"
        assert len(stale) == 1
        assert stale[0].text == "Stale note"
        #endregion

    def test_get_by_entity(self, tmp_dir):
        #region Arrange
        store = AnnotationStore(str(tmp_dir / "annotations.json"))
        ann1 = Annotation.create(
            text="Note about A", about="A", target_entities=["EntityA"]
        )
        ann2 = Annotation.create(
            text="Note about B", about="B", target_entities=["EntityB"]
        )
        ann3 = Annotation.create(
            text="Note about A and B", about="A+B",
            target_entities=["EntityA", "EntityB"],
        )
        store.add(ann1)
        store.add(ann2)
        store.add(ann3)
        #endregion

        #region Act
        result = store.get_by_entity("EntityA")
        #endregion

        #region Assert
        assert len(result) == 2
        texts = {a.text for a in result}
        assert "Note about A" in texts
        assert "Note about A and B" in texts
        #endregion

    def test_update_status(self, tmp_dir):
        #region Arrange
        store = AnnotationStore(str(tmp_dir / "annotations.json"))
        ann = Annotation.create(text="Test", about="Entity")
        store.add(ann)
        #endregion

        #region Act
        store.update_status(ann.annotation_id, "stale")
        result = store.get(ann.annotation_id)
        #endregion

        #region Assert
        assert result.status == "stale"
        #endregion

    def test_update_target_entities(self, tmp_dir):
        #region Arrange
        store = AnnotationStore(str(tmp_dir / "annotations.json"))
        ann = Annotation.create(
            text="Test", about="A", target_entities=["OldEntity"]
        )
        store.add(ann)
        #endregion

        #region Act
        store.update_target_entities(ann.annotation_id, ["NewEntity1", "NewEntity2"])
        result = store.get(ann.annotation_id)
        #endregion

        #region Assert
        assert result.target_entities == ["NewEntity1", "NewEntity2"]
        #endregion

    def test_delete_annotation(self, tmp_dir):
        #region Arrange
        store = AnnotationStore(str(tmp_dir / "annotations.json"))
        ann = Annotation.create(text="Test", about="Entity")
        store.add(ann)
        #endregion

        #region Act
        deleted = store.delete(ann.annotation_id)
        result = store.get(ann.annotation_id)
        #endregion

        #region Assert
        assert deleted is True
        assert result is None
        #endregion

    def test_delete_nonexistent_returns_false(self, tmp_dir):
        #region Arrange
        store = AnnotationStore(str(tmp_dir / "annotations.json"))
        #endregion

        #region Act
        result = store.delete("nonexistent")
        #endregion

        #region Assert
        assert result is False
        #endregion

    def test_persistence_save_and_load(self, tmp_dir):
        #region Arrange
        path = str(tmp_dir / "annotations.json")
        store1 = AnnotationStore(path)
        entities = [Entity(name="Port 8766", type="config", description="Prod port")]
        relations = [Relation(source="RDNet", target="Port 8766", type="configures")]
        ann = Annotation.create(
            text="Must use port 8766",
            about="RDNet Server",
            author="user",
            target_entities=["RDNet Server"],
            extracted_entities=entities,
            extracted_relations=relations,
            created_at="2025-01-01T00:00:00Z",
        )
        store1.add(ann)
        store1.save()
        #endregion

        #region Act
        store2 = AnnotationStore(path)
        result = store2.get(ann.annotation_id)
        #endregion

        #region Assert
        assert result is not None
        assert result.text == "Must use port 8766"
        assert result.author == "user"
        assert result.target_entities == ["RDNet Server"]
        assert len(result.extracted_entities) == 1
        assert result.extracted_entities[0].name == "Port 8766"
        assert result.extracted_entities[0].type == "config"
        assert len(result.extracted_relations) == 1
        assert result.extracted_relations[0].source == "RDNet"
        assert result.extracted_relations[0].target == "Port 8766"
        assert result.extracted_relations[0].type == "configures"
        assert result.created_at == "2025-01-01T00:00:00Z"
        assert result.status == "active"
        #endregion

    def test_count(self, tmp_dir):
        #region Arrange
        store = AnnotationStore(str(tmp_dir / "annotations.json"))
        store.add(Annotation.create(text="A", about="X"))
        store.add(Annotation.create(text="B", about="Y"))
        #endregion

        #region Act
        result = store.count()
        #endregion

        #region Assert
        assert result == 2
        #endregion

    def test_get_nonexistent_returns_none(self, tmp_dir):
        #region Arrange
        store = AnnotationStore(str(tmp_dir / "annotations.json"))
        #endregion

        #region Act
        result = store.get("nonexistent")
        #endregion

        #region Assert
        assert result is None
        #endregion

    def test_annotation_to_dict_and_from_dict_roundtrip(self):
        #region Arrange
        entities = [Entity(name="Foo", type="concept", description="bar")]
        relations = [Relation(source="Foo", target="Bar", type="uses")]
        ann = Annotation.create(
            text="Test text",
            about="Test about",
            author="tester",
            target_entities=["Foo"],
            extracted_entities=entities,
            extracted_relations=relations,
            created_at="2025-01-01T00:00:00Z",
        )
        #endregion

        #region Act
        d = ann.to_dict()
        restored = Annotation.from_dict(d)
        #endregion

        #region Assert
        assert restored.annotation_id == ann.annotation_id
        assert restored.text == "Test text"
        assert restored.about == "Test about"
        assert restored.author == "tester"
        assert restored.target_entities == ["Foo"]
        assert len(restored.extracted_entities) == 1
        assert restored.extracted_entities[0].name == "Foo"
        assert restored.extracted_entities[0].type == "concept"
        assert len(restored.extracted_relations) == 1
        assert restored.extracted_relations[0].source == "Foo"
        assert restored.extracted_relations[0].target == "Bar"
        assert restored.extracted_relations[0].type == "uses"
        assert restored.created_at == "2025-01-01T00:00:00Z"
        assert restored.status == "active"
        #endregion

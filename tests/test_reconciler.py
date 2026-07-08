"""Tests for AnnotationReconciler: post-rebuild annotation reconciliation."""

from graph_rag.ingest.reconciler import AnnotationReconciler
from graph_rag.models import Annotation, Entity
from graph_rag.store.annotation_store import AnnotationStore
from graph_rag.store.graph_store import GraphStore


class TestAnnotationReconciler:
    """Tests for reconciliation after graph rebuild."""

    def test_all_annotations_valid(self, tmp_dir):
        #region Arrange
        graph = GraphStore(str(tmp_dir / "graph.json"))
        graph.add_entity(Entity(name="ServerA", type="component", description=""))
        graph.add_entity(Entity(name="ServerB", type="component", description=""))

        ann_path = str(tmp_dir / "annotations.json")
        store = AnnotationStore(ann_path)
        ann = Annotation.create(
            text="Note about ServerA",
            about="ServerA",
            target_entities=["ServerA"],
        )
        store.add(ann)
        graph.add_annotation_node(ann)
        graph.link_annotation_to_entity(ann.annotation_id, "ServerA", "annotates")
        graph.save()

        reconciler = AnnotationReconciler(threshold=0.85)
        #endregion

        #region Act
        report = reconciler.reconcile(store, graph)
        #endregion

        #region Assert
        assert report.annotations_total == 1
        assert report.annotations_valid == 1
        assert report.annotations_stale == 0
        assert report.annotations_orphaned == 0
        assert report.annotations_auto_relinked == 0
        #endregion

    def test_auto_relink_high_confidence(self, tmp_dir):
        #region Arrange
        graph = GraphStore(str(tmp_dir / "graph.json"))
        graph.add_entity(Entity(name="RDNet Web Server", type="component", description=""))

        ann_path = str(tmp_dir / "annotations.json")
        store = AnnotationStore(ann_path)
        ann = Annotation.create(
            text="Must use port 8766",
            about="RDNet Server",
            target_entities=["RDNet Server"],
        )
        store.add(ann)

        reconciler = AnnotationReconciler(threshold=0.85)
        #endregion

        #region Act
        report = reconciler.reconcile(store, graph)
        #endregion

        #region Assert
        assert report.annotations_total == 1
        assert report.annotations_auto_relinked == 1
        assert report.annotations_stale == 0
        assert len(report.auto_relinked) == 1
        assert "RDNet Web Server" in report.auto_relinked[0]["relinked_to"]

        updated_ann = store.get(ann.annotation_id)
        assert "RDNet Web Server" in updated_ann.target_entities
        assert updated_ann.status == "active"
        #endregion

    def test_stale_low_confidence(self, tmp_dir):
        #region Arrange
        graph = GraphStore(str(tmp_dir / "graph.json"))
        graph.add_entity(Entity(name="Database", type="component", description=""))

        ann_path = str(tmp_dir / "annotations.json")
        store = AnnotationStore(ann_path)
        ann = Annotation.create(
            text="Note about X",
            about="X",
            target_entities=["CompletelyDifferentEntity"],
        )
        store.add(ann)

        reconciler = AnnotationReconciler(threshold=0.85)
        #endregion

        #region Act
        report = reconciler.reconcile(store, graph)
        #endregion

        #region Assert
        assert report.annotations_total == 1
        assert report.annotations_stale == 1
        assert report.annotations_valid == 0
        assert len(report.stale_details) == 1
        assert report.stale_details[0].annotation_id == ann.annotation_id
        assert "CompletelyDifferentEntity" in report.stale_details[0].missing_entities
        assert report.stale_details[0].status == "stale"

        updated_ann = store.get(ann.annotation_id)
        assert updated_ann.status == "stale"
        #endregion

    def test_orphaned_no_candidates(self, tmp_dir):
        #region Arrange
        graph = GraphStore(str(tmp_dir / "graph.json"))

        ann_path = str(tmp_dir / "annotations.json")
        store = AnnotationStore(ann_path)
        ann = Annotation.create(
            text="Note about X",
            about="X",
            target_entities=["MissingEntity"],
        )
        store.add(ann)

        reconciler = AnnotationReconciler(threshold=0.85)
        #endregion

        #region Act
        report = reconciler.reconcile(store, graph)
        #endregion

        #region Assert
        assert report.annotations_total == 1
        assert report.annotations_orphaned == 1
        assert len(report.stale_details) == 1
        assert report.stale_details[0].status == "orphaned"

        updated_ann = store.get(ann.annotation_id)
        assert updated_ann.status == "orphaned"
        #endregion

    def test_partial_stale_some_valid(self, tmp_dir):
        #region Arrange
        graph = GraphStore(str(tmp_dir / "graph.json"))
        graph.add_entity(Entity(name="ServerA", type="component", description=""))

        ann_path = str(tmp_dir / "annotations.json")
        store = AnnotationStore(ann_path)
        ann = Annotation.create(
            text="Note about A and B",
            about="A and B",
            target_entities=["ServerA", "QuantumReactor"],
        )
        store.add(ann)

        reconciler = AnnotationReconciler(threshold=0.85)
        #endregion

        #region Act
        report = reconciler.reconcile(store, graph)
        #endregion

        #region Assert
        assert report.annotations_stale == 1
        assert len(report.stale_details) == 1
        assert "QuantumReactor" in report.stale_details[0].missing_entities
        #endregion

    def test_empty_store_returns_zeros(self, tmp_dir):
        #region Arrange
        graph = GraphStore(str(tmp_dir / "graph.json"))
        store = AnnotationStore(str(tmp_dir / "annotations.json"))
        reconciler = AnnotationReconciler(threshold=0.85)
        #endregion

        #region Act
        report = reconciler.reconcile(store, graph)
        #endregion

        #region Assert
        assert report.annotations_total == 0
        assert report.annotations_valid == 0
        assert report.annotations_stale == 0
        #endregion

    def test_multiple_annotations_mixed(self, tmp_dir):
        #region Arrange
        graph = GraphStore(str(tmp_dir / "graph.json"))
        graph.add_entity(Entity(name="ServerA", type="component", description=""))

        ann_path = str(tmp_dir / "annotations.json")
        store = AnnotationStore(ann_path)

        ann1 = Annotation.create(
            text="Valid note",
            about="ServerA",
            target_entities=["ServerA"],
        )
        ann2 = Annotation.create(
            text="Stale note",
            about="Gone",
            target_entities=["GoneEntity"],
        )
        store.add(ann1)
        store.add(ann2)

        reconciler = AnnotationReconciler(threshold=0.85)
        #endregion

        #region Act
        report = reconciler.reconcile(store, graph)
        #endregion

        #region Assert
        assert report.annotations_total == 2
        assert report.annotations_valid == 1
        assert report.annotations_stale == 1
        #endregion

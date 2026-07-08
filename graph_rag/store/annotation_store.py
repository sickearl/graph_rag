"""Annotation store: JSON-backed persistence for human-authored annotations.

Annotations are stored separately from the document graph (graph.json)
because they are user-authored content that must survive rebuilds.
Only the graph *links* (annotation → entity edges) are recreated during
reconciliation; the annotation records themselves are never deleted by
a rebuild.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from graph_rag.models import Annotation


class AnnotationStore:
    """JSON file-backed store for annotations.

    File format (annotations.json):
        {
          "annotations": [
            { annotation_id, text, about, author, target_entities,
              extracted_entities, extracted_relations, created_at, status }
          ]
        }
    """

    def __init__(self, annotations_path: str):
        self._path = Path(annotations_path)
        self._annotations: dict[str, Annotation] = {}
        if self._path.exists():
            self._load()

    def _load(self) -> None:
        data = json.loads(self._path.read_text(encoding="utf-8"))
        for raw in data.get("annotations", []):
            ann = Annotation.from_dict(raw)
            self._annotations[ann.annotation_id] = ann

    def save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "annotations": [
                ann.to_dict() for ann in self._annotations.values()
            ]
        }
        self._path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def add(self, annotation: Annotation) -> Annotation:
        self._annotations[annotation.annotation_id] = annotation
        return annotation

    def get(self, annotation_id: str) -> Optional[Annotation]:
        return self._annotations.get(annotation_id)

    def list_all(self, status: Optional[str] = None) -> list[Annotation]:
        if status is None:
            return list(self._annotations.values())
        return [
            ann for ann in self._annotations.values()
            if ann.status == status
        ]

    def get_by_entity(self, entity_name: str) -> list[Annotation]:
        return [
            ann for ann in self._annotations.values()
            if entity_name in ann.target_entities
        ]

    def update_status(self, annotation_id: str, status: str) -> bool:
        ann = self._annotations.get(annotation_id)
        if ann is None:
            return False
        ann.status = status
        return True

    def update_target_entities(
        self, annotation_id: str, target_entities: list[str]
    ) -> bool:
        ann = self._annotations.get(annotation_id)
        if ann is None:
            return False
        ann.target_entities = list(target_entities)
        return True

    def delete(self, annotation_id: str) -> bool:
        if annotation_id in self._annotations:
            del self._annotations[annotation_id]
            return True
        return False

    def count(self) -> int:
        return len(self._annotations)

    @staticmethod
    def now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

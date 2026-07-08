"""Annotation reconciler: checks annotation links after a rebuild.

After a rebuild, document-derived entities may have changed (renamed,
removed, or newly created). The reconciler checks each annotation's
target_entities against the current graph and:

1. Auto-relinks high-confidence fuzzy matches (>= threshold)
2. Flags low-confidence matches as stale
3. Marks annotations with no candidates as orphaned

The reconciliation report is returned so the CLI can print it (non-
interactive) and the MCP tool can return it for agent-driven resolution.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Optional

from graph_rag.models import Annotation
from graph_rag.store.annotation_store import AnnotationStore
from graph_rag.store.graph_store import GraphStore


@dataclass
class StaleDetail:
    """Details about a stale annotation needing human resolution."""

    annotation_id: str
    text: str
    about: str
    missing_entities: list[str] = field(default_factory=list)
    suggested_matches: list[dict] = field(default_factory=list)
    status: str = "stale"


@dataclass
class ReconciliationReport:
    """Summary of annotation reconciliation after rebuild."""

    annotations_total: int = 0
    annotations_valid: int = 0
    annotations_auto_relinked: int = 0
    annotations_stale: int = 0
    annotations_orphaned: int = 0
    stale_details: list[StaleDetail] = field(default_factory=list)
    auto_relinked: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "annotations_total": self.annotations_total,
            "annotations_valid": self.annotations_valid,
            "annotations_auto_relinked": self.annotations_auto_relinked,
            "annotations_stale": self.annotations_stale,
            "annotations_orphaned": self.annotations_orphaned,
            "stale_details": [
                {
                    "annotation_id": d.annotation_id,
                    "text": d.text,
                    "about": d.about,
                    "missing_entities": d.missing_entities,
                    "suggested_matches": d.suggested_matches,
                    "status": d.status,
                }
                for d in self.stale_details
            ],
            "auto_relinked": self.auto_relinked,
        }


def _fuzzy_match(
    missing_name: str, candidates: list[str]
) -> Optional[tuple[str, float]]:
    """Find the best fuzzy match for a missing entity name.

    Returns (matched_name, confidence) or None if no candidates.
    """
    if not candidates:
        return None
    best_name = max(
        candidates,
        key=lambda c: SequenceMatcher(
            None, missing_name.lower(), c.lower()
        ).ratio(),
    )
    confidence = SequenceMatcher(
        None, missing_name.lower(), best_name.lower()
    ).ratio()
    return best_name, confidence


class AnnotationReconciler:
    """Reconciles annotations against the current graph state.

    Called after a rebuild to check if annotation target_entities still
    exist in the graph. Auto-relinks high-confidence matches, flags the
    rest as stale for human/agent resolution.
    """

    def __init__(self, threshold: float = 0.85):
        self._threshold = threshold

    def reconcile(
        self,
        annotation_store: AnnotationStore,
        graph_store: GraphStore,
    ) -> ReconciliationReport:
        """Check all annotations and update their links/status.

        Side effects:
        - Auto-relinked annotations have their target_entities updated
          in the annotation store and graph links recreated.
        - Stale/orphaned annotations have their status updated.

        Returns:
            ReconciliationReport with full details.
        """
        report = ReconciliationReport()
        all_annotations = annotation_store.list_all()
        current_entities = graph_store.get_all_entity_names()
        report.annotations_total = len(all_annotations)

        for ann in all_annotations:
            missing: list[str] = []
            valid: list[str] = []
            suggested: list[dict] = []
            auto_relinked_entities: list[str] = []

            for target in ann.target_entities:
                if target in current_entities:
                    valid.append(target)
                    continue

                missing.append(target)
                match = _fuzzy_match(target, current_entities)
                if match and match[1] >= self._threshold:
                    auto_relinked_entities.append(match[0])
                    suggested.append({
                        "original": target,
                        "suggested": match[0],
                        "confidence": round(match[1], 4),
                        "auto_relinked": True,
                    })
                elif match:
                    suggested.append({
                        "original": target,
                        "suggested": match[0],
                        "confidence": round(match[1], 4),
                        "auto_relinked": False,
                    })
                else:
                    suggested.append({
                        "original": target,
                        "suggested": None,
                        "confidence": 0.0,
                        "auto_relinked": False,
                    })

            new_targets = list(dict.fromkeys(valid + auto_relinked_entities))

            if not missing:
                report.annotations_valid += 1
                ann.status = "active"
                graph_store.remove_annotation_node(ann.annotation_id)
                graph_store.add_annotation_node(ann)
                for t in new_targets:
                    graph_store.link_annotation_to_entity(
                        ann.annotation_id, t, "annotates"
                    )
            elif auto_relinked_entities and len(auto_relinked_entities) >= len(missing):
                report.annotations_auto_relinked += 1
                annotation_store.update_target_entities(
                    ann.annotation_id, new_targets
                )
                ann.status = "active"
                graph_store.remove_annotation_node(ann.annotation_id)
                graph_store.add_annotation_node(ann)
                for t in new_targets:
                    graph_store.link_annotation_to_entity(
                        ann.annotation_id, t, "annotates"
                    )
                report.auto_relinked.append({
                    "annotation_id": ann.annotation_id,
                    "text": ann.text,
                    "relinked_to": auto_relinked_entities,
                })
            else:
                non_auto_suggestions = [
                    s for s in suggested if not s.get("auto_relinked")
                ]
                has_suggestions = any(
                    s.get("suggested") for s in non_auto_suggestions
                )
                if new_targets or has_suggestions:
                    report.annotations_stale += 1
                    ann.status = "stale"
                    report.stale_details.append(StaleDetail(
                        annotation_id=ann.annotation_id,
                        text=ann.text,
                        about=ann.about,
                        missing_entities=missing,
                        suggested_matches=non_auto_suggestions,
                        status="stale",
                    ))
                    graph_store.remove_annotation_node(ann.annotation_id)
                    graph_store.add_annotation_node(ann)
                    for t in valid:
                        graph_store.link_annotation_to_entity(
                            ann.annotation_id, t, "annotates"
                        )
                else:
                    report.annotations_orphaned += 1
                    ann.status = "orphaned"
                    report.stale_details.append(StaleDetail(
                        annotation_id=ann.annotation_id,
                        text=ann.text,
                        about=ann.about,
                        missing_entities=missing,
                        suggested_matches=suggested,
                        status="orphaned",
                    ))
                    graph_store.remove_annotation_node(ann.annotation_id)
                    graph_store.add_annotation_node(ann)

        return report

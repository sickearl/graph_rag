"""Failed chunk store: JSON-backed persistence for chunks that failed entity extraction.

When extraction fails for a chunk (after all retries), the chunk ID and
metadata are persisted here so that a later ``retry_extraction`` call can
re-attempt extraction without re-ingesting the entire source.

File format (failed_chunks.json):
    {
      "last_updated": "2025-07-24T17:26:46",
      "failed_chunks": [
        { "chunk_id", "source", "source_path", "error", "failed_at" }
      ]
    }
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


class FailedChunkStore:
    """JSON file-backed store for chunks that failed entity extraction.

    Each ingestion run *replaces* the entire content (source of truth
    for the current state).  ``retry_extraction`` reads this file, retries
    the listed chunks, and updates the file with only those that are
    still failing.
    """

    def __init__(self, failed_chunks_path: str):
        self._path = Path(failed_chunks_path)

    def load(self) -> list[dict[str, Any]]:
        """Load the list of failed chunk entries from disk.

        Returns an empty list if the file does not exist or is empty.
        """
        if not self._path.exists():
            return []
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, ValueError):
            return []
        return data.get("failed_chunks", [])

    def save(self, entries: list[dict[str, Any]]) -> None:
        """Replace the file content with the given entries.

        If ``entries`` is empty the file is deleted (clean state).
        """
        if not entries:
            self.clear()
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "last_updated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "failed_chunks": entries,
        }
        self._path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def clear(self) -> None:
        """Delete the file if it exists."""
        if self._path.exists():
            self._path.unlink()

    def replace(self, entries: list[dict[str, Any]]) -> None:
        """Replace all failed chunks with the given list (alias for save)."""
        self.save(entries)

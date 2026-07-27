"""Index-free session discovery using transcript head/tail records."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from agentlab.storage.paths import StoragePaths
from agentlab.storage.transcript import SCHEMA_VERSION, TranscriptEntry, TranscriptIntegrityError


@dataclass(frozen=True, slots=True)
class SessionSummary:
    session_id: str
    title: str
    created_at: str
    updated_at: str
    event_count: int
    workspace: str
    schema_version: int = SCHEMA_VERSION

    @property
    def legacy(self) -> bool:
        return self.schema_version != SCHEMA_VERSION


def _reverse_lines(path: Path, *, chunk_size: int = 8192) -> Iterator[bytes]:
    with path.open("rb") as handle:
        handle.seek(0, 2)
        position = handle.tell()
        remainder = b""
        while position > 0:
            size = min(chunk_size, position)
            position -= size
            handle.seek(position)
            block = handle.read(size) + remainder
            lines = block.split(b"\n")
            remainder = lines[0]
            for line in reversed(lines[1:]):
                if line:
                    yield line
        if remainder:
            yield remainder


class SessionCatalog:
    def __init__(self, paths: StoragePaths) -> None:
        self.paths = paths

    def _summary(self, path: Path) -> SessionSummary:
        with path.open("rb") as handle:
            first_line = handle.readline()
        try:
            first = TranscriptEntry.from_dict(json.loads(first_line.decode("utf-8")))
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
            raise TranscriptIntegrityError(f"Invalid transcript header: {path}") from exc
        if first.type != "session_start" or first.seq != 0:
            raise TranscriptIntegrityError(f"Invalid transcript header: {path}")
        last = first
        latest_title = str(first.payload.get("title") or "").strip()
        fallback = ""
        for line in _reverse_lines(path):
            try:
                entry = TranscriptEntry.from_dict(json.loads(line.decode("utf-8")))
            except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError, TranscriptIntegrityError):
                continue
            if last is first:
                last = entry
            if not latest_title and entry.type == "session_metadata":
                latest_title = str(entry.payload.get("title") or "").strip()
            if not fallback and entry.type == "message" and entry.payload.get("role") == "user":
                fallback = " ".join(str(entry.payload.get("content") or "").split())[:80]
            if latest_title or fallback:
                break
        return SessionSummary(
            session_id=first.session_id,
            title=latest_title or fallback or "Untitled session",
            created_at=first.timestamp,
            updated_at=last.timestamp,
            event_count=last.seq + 1,
            workspace=str(first.payload.get("workspace") or ""),
            schema_version=first.schema_version,
        )

    def list(self) -> list[SessionSummary]:
        if not self.paths.project_root.exists():
            return []
        summaries: list[SessionSummary] = []
        for path in self.paths.project_root.glob("*.jsonl"):
            try:
                summary = self._summary(path)
            except (OSError, TranscriptIntegrityError):
                continue
            if summary.workspace and Path(summary.workspace).resolve(strict=False) != self.paths.workspace:
                continue
            summaries.append(summary)
        return sorted(summaries, key=lambda item: item.updated_at, reverse=True)

    def get(self, session_id: str) -> SessionSummary | None:
        path = self.paths.transcript_path(session_id)
        return self._summary(path) if path.exists() else None

    def latest(self) -> SessionSummary | None:
        items = self.list()
        return items[0] if items else None

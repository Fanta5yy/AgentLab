"""User-scoped prompt recall history, deliberately separate from transcripts."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from agentlab.storage._atomic import exclusive_lock
from agentlab.storage.paths import StoragePaths
from agentlab.storage.transcript import now_iso


@dataclass(frozen=True, slots=True)
class PromptHistoryEntry:
    text: str
    mode: str
    session_id: str
    created_at: str
    schema_version: int = 1

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "text": self.text,
            "mode": self.mode,
            "session_id": self.session_id,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, value: object) -> "PromptHistoryEntry | None":
        if not isinstance(value, dict):
            return None
        text = value.get("text")
        mode = value.get("mode")
        session_id = value.get("session_id")
        created_at = value.get("created_at")
        if not isinstance(text, str) or not text.strip():
            return None
        if mode not in {"prompt", "shell"}:
            return None
        if not isinstance(session_id, str) or not isinstance(created_at, str):
            return None
        try:
            schema_version = int(value.get("schema_version") or 1)
        except (TypeError, ValueError):
            return None
        return cls(
            text=text,
            mode=mode,
            session_id=session_id,
            created_at=created_at,
            schema_version=schema_version,
        )


class PromptHistoryStore:
    """Prompt history shared by all sessions of one workspace.

    Records remain JSONL and are never trimmed automatically. Consecutive
    identical entries in the same mode are collapsed while holding the write
    lock; this gives recall the Claude Code behaviour without rewriting old
    history or making a broken trailing line fatal.
    """

    def __init__(self, paths: StoragePaths) -> None:
        self.paths = paths
        self.paths.ensure_roots()
        self.path = paths.prompt_history_path()
        self.lock_path = paths.prompt_history_lock_path()

    def append(self, text: str, *, mode: str, session_id: str) -> PromptHistoryEntry | None:
        if mode not in {"prompt", "shell"}:
            raise ValueError(f"Unsupported prompt history mode: {mode}")
        if not text.strip():
            return None
        entry = PromptHistoryEntry(text, mode, session_id, now_iso())
        encoded = (json.dumps(entry.to_dict(), ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        with exclusive_lock(self.lock_path):
            previous = self._latest_valid_entry()
            if previous is not None and previous.text == text and previous.mode == mode:
                return previous
            self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
            try:
                view = memoryview(encoded)
                while view:
                    written = os.write(fd, view)
                    if written <= 0:  # pragma: no cover - defensive OS boundary
                        raise OSError("Prompt history append made no progress")
                    view = view[written:]
                os.fsync(fd)
            finally:
                os.close(fd)
        return entry

    def _latest_valid_entry(self) -> PromptHistoryEntry | None:
        """Read the newest valid row while the caller holds ``lock_path``."""

        if not self.path.exists():
            return None
        try:
            with self.path.open("r", encoding="utf-8", errors="replace") as handle:
                rows = handle.readlines()
        except (OSError, UnicodeError):
            return None
        for line in reversed(rows):
            try:
                entry = PromptHistoryEntry.from_dict(json.loads(line))
            except json.JSONDecodeError:
                continue
            if entry is not None:
                return entry
        return None

    def read(self) -> list[PromptHistoryEntry]:
        if not self.path.exists():
            return []
        entries: list[PromptHistoryEntry] = []
        try:
            with self.path.open("r", encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    try:
                        parsed = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    entry = PromptHistoryEntry.from_dict(parsed)
                    if entry is not None:
                        entries.append(entry)
        except (OSError, UnicodeError):
            return []
        return entries

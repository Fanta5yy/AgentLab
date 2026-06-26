"""Session persistence, checkpoints, and rewind metadata."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from agentlab.config import DEFAULT_SESSION_DIR
from agentlab.core.models import AgentEvent

CHECKPOINT_DIR = ".agentlab/checkpoints"


@dataclass(slots=True)
class SessionEvent:
    type: str
    payload: dict[str, Any]
    created_at: str


@dataclass(slots=True)
class CheckpointFile:
    path: str
    exists: bool
    content: str = ""


@dataclass(slots=True)
class CheckpointRecord:
    checkpoint_id: str
    label: str
    files: list[CheckpointFile]
    created_at: str


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class SessionStore:
    """Append-only JSONL sessions under the workspace."""

    def __init__(self, cwd: Path, session_id: str | None = None) -> None:
        self.cwd = cwd.resolve()
        self.root = self.cwd / DEFAULT_SESSION_DIR
        self.root.mkdir(parents=True, exist_ok=True)
        self.session_id = session_id or datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:8]
        self.path = self.root / f"{self.session_id}.jsonl"
        self.checkpoint_root = self.cwd / CHECKPOINT_DIR / self.session_id
        self.checkpoint_root.mkdir(parents=True, exist_ok=True)
        if session_id and not self.path.exists():
            raise FileNotFoundError(f"Session not found: {session_id}")

    @classmethod
    def list_sessions(cls, cwd: Path) -> list[str]:
        root = cwd.resolve() / DEFAULT_SESSION_DIR
        if not root.exists():
            return []
        return sorted(file.stem for file in root.glob("*.jsonl"))

    def append(self, event_type: str, payload: dict[str, Any]) -> SessionEvent:
        event = SessionEvent(event_type, payload, now_iso())
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(asdict(event), ensure_ascii=False) + "\n")
        return event

    def append_ui_event(self, payload: dict[str, Any]) -> SessionEvent:
        return self.append("ui_event", payload)

    def append_runtime_event(self, event: AgentEvent) -> SessionEvent:
        return self.append("runtime_event", event.to_record())

    def append_context_summary(self, payload: dict[str, Any]) -> SessionEvent:
        return self.append("context_summary", payload)

    def append_message(self, payload: dict[str, Any]) -> SessionEvent:
        return self.append("message", payload)

    def load(self) -> list[SessionEvent]:
        if not self.path.exists():
            return []
        events: list[SessionEvent] = []
        with self.path.open("r", encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                data = json.loads(line)
                events.append(SessionEvent(type=data["type"], payload=data["payload"], created_at=data["created_at"]))
        return events

    def messages(self) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        for event in self.load():
            if event.type == "message":
                messages.append(event.payload)
        return messages

    def load_runtime_events(self) -> list[AgentEvent]:
        events: list[AgentEvent] = []
        for item in self.load():
            if item.type not in {"runtime_event", "ui_event"}:
                continue
            payload = dict(item.payload)
            run_id = str(payload.pop("run_id", ""))
            name = str(payload.pop("event", ""))
            if not name or not run_id:
                continue
            events.append(AgentEvent(event=name, run_id=run_id, payload=payload))
        return events

    def latest_context_summary(self) -> str:
        for event in reversed(self.load()):
            if event.type == "context_summary":
                return str(event.payload.get("summary", ""))
        return ""

    def checkpoint(self, label: str, files: list[str]) -> str:
        checkpoint_id = f"cp-{uuid4().hex[:12]}"
        record = CheckpointRecord(
            checkpoint_id=checkpoint_id,
            label=label,
            files=[self._snapshot_file(file) for file in files],
            created_at=now_iso(),
        )
        self._write_checkpoint_record(record)
        self.append("checkpoint", {"checkpoint_id": checkpoint_id, "label": label, "files": [file.path for file in record.files]})
        return checkpoint_id

    def list_checkpoints(self) -> list[CheckpointRecord]:
        records: list[CheckpointRecord] = []
        for file in sorted(self.checkpoint_root.glob("*.json")):
            data = json.loads(file.read_text(encoding="utf-8"))
            records.append(
                CheckpointRecord(
                    checkpoint_id=data["checkpoint_id"],
                    label=data["label"],
                    files=[CheckpointFile(**item) for item in data["files"]],
                    created_at=data["created_at"],
                )
            )
        return records

    def latest_checkpoint(self) -> CheckpointRecord | None:
        records = self.list_checkpoints()
        return records[-1] if records else None

    def get_checkpoint(self, checkpoint_id: str) -> CheckpointRecord | None:
        try:
            return self._load_checkpoint_record(checkpoint_id)
        except FileNotFoundError:
            return None

    def find_checkpoint_event_index(self, checkpoint_id: str) -> int | None:
        for index, event in enumerate(self.load()):
            if event.type == "checkpoint" and event.payload.get("checkpoint_id") == checkpoint_id:
                return index
        return None

    def restore_checkpoint(self, checkpoint_id: str) -> None:
        record = self._load_checkpoint_record(checkpoint_id)
        for file in record.files:
            path = self.cwd / file.path
            if file.exists:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(file.content, encoding="utf-8")
            elif path.exists():
                path.unlink()

    def rewind_conversation(self, event_index: int) -> None:
        events = self.load()
        kept: list[SessionEvent] = []
        message_count = 0
        for event in events:
            if event.type != "message":
                kept.append(event)
                continue
            if message_count >= max(0, event_index):
                continue
            kept.append(event)
            message_count += 1
        self._rewrite_events(kept)

    def rewind_events(self, event_index: int) -> None:
        events = self.load()
        self._rewrite_events(events[: max(0, event_index)])

    def rewind_to_checkpoint_event(self, checkpoint_id: str) -> None:
        index = self.find_checkpoint_event_index(checkpoint_id)
        if index is None:
            raise FileNotFoundError(f"Checkpoint event not found: {checkpoint_id}")
        self.rewind_events(index + 1)

    def rewind_to_checkpoint(self, checkpoint_id: str, *, restore_code: bool = True) -> None:
        if restore_code:
            self.restore_checkpoint(checkpoint_id)

    def rewind(self, checkpoint_id: str, scope: str = "both") -> CheckpointRecord:
        record = self._load_checkpoint_record(checkpoint_id)
        if scope in {"code", "both"}:
            self.restore_checkpoint(checkpoint_id)
        if scope in {"conversation", "both"}:
            self.rewind_to_checkpoint_event(checkpoint_id)
        return record

    def _snapshot_file(self, relative_path: str) -> CheckpointFile:
        path = (self.cwd / relative_path).resolve()
        try:
            path.relative_to(self.cwd)
        except ValueError:
            return CheckpointFile(path=relative_path, exists=False, content="")
        if not path.exists() or not path.is_file():
            return CheckpointFile(path=relative_path, exists=False, content="")
        return CheckpointFile(path=relative_path, exists=True, content=path.read_text(encoding="utf-8", errors="replace"))

    def _write_checkpoint_record(self, record: CheckpointRecord) -> None:
        path = self.checkpoint_root / f"{record.checkpoint_id}.json"
        path.write_text(json.dumps(asdict(record), ensure_ascii=False, indent=2), encoding="utf-8")

    def _load_checkpoint_record(self, checkpoint_id: str) -> CheckpointRecord:
        path = self.checkpoint_root / f"{checkpoint_id}.json"
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_id}")
        data = json.loads(path.read_text(encoding="utf-8"))
        return CheckpointRecord(
            checkpoint_id=data["checkpoint_id"],
            label=data["label"],
            files=[CheckpointFile(**item) for item in data["files"]],
            created_at=data["created_at"],
        )

    def _rewrite_events(self, events: list[SessionEvent]) -> None:
        with self.path.open("w", encoding="utf-8") as file:
            for event in events:
                file.write(json.dumps(asdict(event), ensure_ascii=False) + "\n")

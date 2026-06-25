"""Session persistence and lightweight checkpoints."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from agentlab.config import DEFAULT_SESSION_DIR


@dataclass(slots=True)
class SessionEvent:
    type: str
    payload: dict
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
        if session_id and not self.path.exists():
            raise FileNotFoundError(f"Session not found: {session_id}")

    @classmethod
    def list_sessions(cls, cwd: Path) -> list[str]:
        root = cwd.resolve() / DEFAULT_SESSION_DIR
        if not root.exists():
            return []
        return sorted(file.stem for file in root.glob("*.jsonl"))

    def append(self, event_type: str, payload: dict) -> SessionEvent:
        event = SessionEvent(event_type, payload, now_iso())
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(asdict(event), ensure_ascii=False) + "\n")
        return event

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

    def messages(self) -> list[dict]:
        messages: list[dict] = []
        for event in self.load():
            if event.type == "message":
                messages.append(event.payload)
        return messages

    def checkpoint(self, label: str, files: list[str]) -> None:
        self.append("checkpoint", {"label": label, "files": files})


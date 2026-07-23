"""Subagent transcript and lifecycle metadata storage."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agentlab.storage._atomic import atomic_write_json
from agentlab.storage.paths import StoragePaths
from agentlab.storage.transcript import TranscriptWriter, now_iso


class SubagentStore:
    def __init__(self, paths: StoragePaths, session_id: str) -> None:
        self.paths = paths
        self.session_id = session_id
        self.paths.ensure_roots()
        self.root = self.paths.session_root(self.session_id) / "subagents"
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            self.root.chmod(0o700)
        except OSError:
            pass

    def transcript(self, agent_id: str, *, task_list_id: str) -> TranscriptWriter:
        root = self.paths.subagent_root(self.session_id, agent_id)
        root.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            root.parent.chmod(0o700)
        except OSError:
            pass
        path = root.with_suffix(".jsonl")
        return TranscriptWriter(path, agent_id, workspace=str(self.paths.workspace), task_list_id=task_list_id)

    def meta_path(self, agent_id: str) -> Path:
        root = self.paths.subagent_root(self.session_id, agent_id)
        return root.with_suffix(".meta.json")

    def put_meta(self, agent_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        value = dict(payload)
        value["agent_id"] = agent_id
        value["updated_at"] = now_iso()
        atomic_write_json(self.meta_path(agent_id), value)
        return value

    def get_meta(self, agent_id: str) -> dict[str, Any] | None:
        path = self.meta_path(agent_id)
        if not path.exists():
            return None
        return dict(json.loads(path.read_text(encoding="utf-8")))

    def list_meta(self) -> list[dict[str, Any]]:
        if not self.root.exists():
            return []
        return [dict(json.loads(path.read_text(encoding="utf-8"))) for path in sorted(self.root.glob("*.meta.json"))]

    def mark_stale_interrupted(self) -> list[dict[str, Any]]:
        changed: list[dict[str, Any]] = []
        for meta in self.list_meta():
            if meta.get("status") in {"queued", "running", "waiting_permission", "idle"}:
                meta["status"] = "interrupted"
                changed.append(self.put_meta(str(meta["agent_id"]), meta))
        return changed

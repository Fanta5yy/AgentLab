"""Content-addressed workspace checkpoints associated with user messages."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from agentlab.storage._atomic import atomic_write_json, exclusive_lock
from agentlab.storage.artifacts import ArtifactStore
from agentlab.storage.paths import StoragePaths
from agentlab.storage.transcript import now_iso

if TYPE_CHECKING:
    from agentlab.workspace.mutations import FileSnapshot


@dataclass(slots=True)
class CheckpointFile:
    path: str
    exists: bool
    digest: str = ""
    artifact: str = ""
    mode: int = 0o600

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class Checkpoint:
    checkpoint_id: str
    message_id: str
    entry_id: str
    parent_checkpoint_id: str = ""
    permission_mode: str = "default"
    task_state: list[dict[str, Any]] = field(default_factory=list)
    plan_state: dict[str, Any] = field(default_factory=dict)
    goal_state: dict[str, Any] = field(default_factory=dict)
    manifest: dict[str, CheckpointFile] = field(default_factory=dict)
    created_at: str = ""
    end_manifest: dict[str, CheckpointFile] = field(default_factory=dict)
    finalized_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_id": self.checkpoint_id,
            "message_id": self.message_id,
            "entry_id": self.entry_id,
            "parent_checkpoint_id": self.parent_checkpoint_id,
            "permission_mode": self.permission_mode,
            "task_state": self.task_state,
            "plan_state": self.plan_state,
            "goal_state": self.goal_state,
            "manifest": {key: value.to_dict() for key, value in self.manifest.items()},
            "created_at": self.created_at,
            "end_manifest": {key: value.to_dict() for key, value in self.end_manifest.items()},
            "finalized_at": self.finalized_at,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Checkpoint":
        return cls(
            checkpoint_id=str(value.get("checkpoint_id") or ""),
            message_id=str(value.get("message_id") or ""),
            entry_id=str(value.get("entry_id") or ""),
            parent_checkpoint_id=str(value.get("parent_checkpoint_id") or ""),
            permission_mode=str(value.get("permission_mode") or "default"),
            task_state=[dict(item) for item in value.get("task_state", []) if isinstance(item, dict)],
            plan_state=dict(value.get("plan_state") or {}),
            goal_state=dict(value.get("goal_state") or {}),
            manifest={str(key): CheckpointFile(**dict(item)) for key, item in dict(value.get("manifest") or {}).items()},
            created_at=str(value.get("created_at") or ""),
            end_manifest={str(key): CheckpointFile(**dict(item)) for key, item in dict(value.get("end_manifest") or {}).items()},
            finalized_at=str(value.get("finalized_at") or ""),
        )


class CheckpointStore:
    def __init__(self, paths: StoragePaths, session_id: str, artifacts: ArtifactStore) -> None:
        self.paths = paths
        self.session_id = session_id
        self.artifacts = artifacts
        self.root = paths.session_root(session_id) / "checkpoints"
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.index_path = self.root / "index.json"
        self.lock_path = self.root / ".lock"
        if not self.index_path.exists():
            atomic_write_json(self.index_path, {"current_checkpoint_id": "", "head_manifest": {}, "checkpoints": []})

    def _read_index(self) -> dict[str, Any]:
        try:
            value = json.loads(self.index_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise RuntimeError("Checkpoint index is invalid") from exc
        if not isinstance(value, dict):
            raise RuntimeError("Checkpoint index is invalid")
        value.setdefault("current_checkpoint_id", "")
        value.setdefault("head_manifest", {})
        value.setdefault("checkpoints", [])
        return value

    def _write_index(self, value: dict[str, Any]) -> None:
        atomic_write_json(self.index_path, value)

    def _path(self, checkpoint_id: str) -> Path:
        if not checkpoint_id or "/" in checkpoint_id:
            raise ValueError("Invalid checkpoint id")
        return self.root / f"{checkpoint_id}.json"

    def list(self) -> list[Checkpoint]:
        index = self._read_index()
        records: list[Checkpoint] = []
        for checkpoint_id in index["checkpoints"]:
            path = self._path(str(checkpoint_id))
            if not path.exists():
                raise RuntimeError(f"Checkpoint is missing: {checkpoint_id}")
            records.append(Checkpoint.from_dict(json.loads(path.read_text(encoding="utf-8"))))
        return records

    def get(self, checkpoint_id: str) -> Checkpoint | None:
        path = self._path(checkpoint_id)
        if not path.exists():
            return None
        return Checkpoint.from_dict(json.loads(path.read_text(encoding="utf-8")))

    @property
    def current_checkpoint_id(self) -> str:
        return str(self._read_index().get("current_checkpoint_id") or "")

    def head_manifest(self) -> dict[str, CheckpointFile]:
        return {str(key): CheckpointFile(**dict(item)) for key, item in dict(self._read_index().get("head_manifest") or {}).items()}

    def create(
        self,
        *,
        message_id: str,
        entry_id: str,
        permission_mode: str,
        task_state: list[dict[str, Any]],
        plan_state: dict[str, Any],
        goal_state: dict[str, Any] | None = None,
    ) -> Checkpoint:
        with exclusive_lock(self.lock_path):
            index = self._read_index()
            parent = str(index.get("current_checkpoint_id") or "")
            manifest = {str(key): CheckpointFile(**dict(item)) for key, item in dict(index.get("head_manifest") or {}).items()}
            checkpoint = Checkpoint(
                checkpoint_id=f"checkpoint-{uuid4().hex[:16]}",
                message_id=message_id,
                entry_id=entry_id,
                parent_checkpoint_id=parent,
                permission_mode=permission_mode,
                task_state=task_state,
                plan_state=plan_state,
                goal_state=dict(goal_state or {}),
                manifest=manifest,
                created_at=now_iso(),
            )
            atomic_write_json(self._path(checkpoint.checkpoint_id), checkpoint.to_dict())
            ids = [str(item) for item in index.get("checkpoints", [])] + [checkpoint.checkpoint_id]
            index["checkpoints"] = ids
            index["current_checkpoint_id"] = checkpoint.checkpoint_id
            self._write_index(index)
            return checkpoint

    def capture_before(self, checkpoint_id: str, snapshots: list[FileSnapshot]) -> Checkpoint | None:
        if not checkpoint_id:
            return None
        with exclusive_lock(self.lock_path):
            checkpoint = self.get(checkpoint_id)
            if checkpoint is None:
                return None
            changed = False
            for snapshot in snapshots:
                path = snapshot.version.path
                if path in checkpoint.manifest:
                    continue
                artifact = self.artifacts.put(snapshot.raw_bytes, display_name=path) if snapshot.version.exists else None
                checkpoint.manifest[path] = CheckpointFile(path, snapshot.version.exists, snapshot.version.sha256, artifact.sha256 if artifact else "", snapshot.mode)
                changed = True
            if changed:
                atomic_write_json(self._path(checkpoint_id), checkpoint.to_dict())
            return checkpoint

    def update_head(self, snapshots: list[FileSnapshot]) -> None:
        with exclusive_lock(self.lock_path):
            index = self._read_index()
            head = dict(index.get("head_manifest") or {})
            for snapshot in snapshots:
                artifact = self.artifacts.put(snapshot.raw_bytes, display_name=snapshot.version.path) if snapshot.version.exists else None
                head[snapshot.version.path] = CheckpointFile(
                    snapshot.version.path,
                    snapshot.version.exists,
                    snapshot.version.sha256,
                    artifact.sha256 if artifact else "",
                    snapshot.mode,
                ).to_dict()
            index["head_manifest"] = head
            self._write_index(index)

    def finalize(self, checkpoint_id: str) -> Checkpoint | None:
        """Freeze the tracked workspace state at the end of a user turn."""

        if not checkpoint_id:
            return None
        with exclusive_lock(self.lock_path):
            checkpoint = self.get(checkpoint_id)
            if checkpoint is None:
                return None
            index = self._read_index()
            checkpoint.end_manifest = {
                str(key): CheckpointFile(**dict(item))
                for key, item in dict(index.get("head_manifest") or {}).items()
            }
            checkpoint.finalized_at = now_iso()
            atomic_write_json(self._path(checkpoint_id), checkpoint.to_dict())
            return checkpoint

    def set_head_to_checkpoint(self, checkpoint: Checkpoint) -> None:
        with exclusive_lock(self.lock_path):
            index = self._read_index()
            index["head_manifest"] = {key: value.to_dict() for key, value in checkpoint.manifest.items()}
            index["current_checkpoint_id"] = checkpoint.checkpoint_id
            self._write_index(index)

    def set_current(self, checkpoint_id: str) -> None:
        with exclusive_lock(self.lock_path):
            index = self._read_index()
            if checkpoint_id not in index.get("checkpoints", []):
                raise ValueError(f"Checkpoint not found: {checkpoint_id}")
            index["current_checkpoint_id"] = checkpoint_id
            self._write_index(index)

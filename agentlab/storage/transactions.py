"""Recoverable sandbox apply transactions backing /undo."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

from agentlab.storage._atomic import atomic_write_bytes, atomic_write_json, exclusive_lock
from agentlab.storage.artifacts import ArtifactStore
from agentlab.storage.paths import StoragePaths
from agentlab.storage.transcript import now_iso


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(slots=True)
class TransactionFile:
    path: str
    before_exists: bool
    before_artifact: str = ""
    before_digest: str = ""
    after_exists: bool = False
    after_digest: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "before_exists": self.before_exists,
            "before_artifact": self.before_artifact,
            "before_digest": self.before_digest,
            "after_exists": self.after_exists,
            "after_digest": self.after_digest,
        }


@dataclass(slots=True)
class Transaction:
    transaction_id: str
    label: str
    files: list[TransactionFile]
    status: str = "applied"
    originating_entry_id: str = ""
    created_at: str = ""
    undone_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "transaction_id": self.transaction_id,
            "label": self.label,
            "files": [item.to_dict() for item in self.files],
            "status": self.status,
            "originating_entry_id": self.originating_entry_id,
            "created_at": self.created_at,
            "undone_at": self.undone_at,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Transaction":
        return cls(
            transaction_id=str(raw.get("transaction_id") or ""),
            label=str(raw.get("label") or ""),
            files=[TransactionFile(**dict(item)) for item in raw.get("files", [])],
            status=str(raw.get("status") or "applied"),
            originating_entry_id=str(raw.get("originating_entry_id") or ""),
            created_at=str(raw.get("created_at") or ""),
            undone_at=str(raw.get("undone_at") or ""),
        )


class TransactionStore:
    def __init__(self, paths: StoragePaths, session_id: str, artifacts: ArtifactStore | None = None) -> None:
        self.paths = paths
        self.session_id = session_id
        self.paths.ensure_roots()
        self.artifacts = artifacts or ArtifactStore(paths, session_id)
        self.root = paths.session_root(session_id) / "transactions"
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            self.root.chmod(0o700)
        except OSError:
            pass
        self.lock_path = self.root / ".lock"

    def record(
        self,
        label: str,
        files: list[dict[str, Any] | TransactionFile],
        *,
        originating_entry_id: str = "",
    ) -> Transaction:
        normalized: list[TransactionFile] = []
        for raw in files:
            if isinstance(raw, TransactionFile):
                normalized.append(raw)
                continue
            item = dict(raw)
            before_content = item.pop("before_content", b"")
            if isinstance(before_content, str):
                before_content = before_content.encode("utf-8")
            before_exists = bool(item.get("before_exists"))
            artifact = self.artifacts.put(before_content, display_name=str(item.get("path") or "")) if before_exists else None
            normalized.append(
                TransactionFile(
                    path=str(item.get("path") or ""),
                    before_exists=before_exists,
                    before_artifact=artifact.sha256 if artifact else "",
                    before_digest=str(item.get("before_digest") or item.get("before_hash") or (_digest(before_content) if before_exists else "")),
                    after_exists=bool(item.get("after_exists")),
                    after_digest=str(item.get("after_digest") or item.get("after_hash") or ""),
                )
            )
        transaction = Transaction(str(uuid4()), label, normalized, originating_entry_id=originating_entry_id, created_at=now_iso())
        with exclusive_lock(self.lock_path):
            atomic_write_json(self.paths.transaction_path(self.session_id, transaction.transaction_id), transaction.to_dict())
        return transaction

    def list(self) -> list[Transaction]:
        records: list[Transaction] = []
        for path in self.root.glob("*.json"):
            try:
                records.append(Transaction.from_dict(json.loads(path.read_text(encoding="utf-8"))))
            except (OSError, ValueError, TypeError) as exc:
                raise RuntimeError(f"Invalid transaction file: {path}") from exc
        return sorted(records, key=lambda item: item.created_at)

    def get(self, transaction_id: str) -> Transaction | None:
        path = self.paths.transaction_path(self.session_id, transaction_id)
        if not path.exists():
            return None
        return Transaction.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def latest_applied(self) -> Transaction | None:
        return next((item for item in reversed(self.list()) if item.status == "applied"), None)

    def set_originating_entry(self, transaction_id: str, entry_id: str) -> Transaction:
        with exclusive_lock(self.lock_path):
            transaction = self.get(transaction_id)
            if transaction is None:
                raise KeyError(f"Transaction not found: {transaction_id}")
            transaction.originating_entry_id = entry_id
            atomic_write_json(self.paths.transaction_path(self.session_id, transaction_id), transaction.to_dict())
            return transaction

    def undo(self, transaction_id: str) -> Transaction:
        with exclusive_lock(self.lock_path):
            transaction = self.get(transaction_id)
            if transaction is None:
                raise KeyError(f"Transaction not found: {transaction_id}")
            if transaction.status != "applied":
                raise RuntimeError(f"Transaction is not applied: {transaction_id}")
            resolved: list[tuple[TransactionFile, Path]] = []
            for item in transaction.files:
                target = self.paths.assert_within(self.paths.workspace / item.path, self.paths.workspace)
                if target.exists() != item.after_exists:
                    raise RuntimeError(f"Cannot undo because file changed after apply: {item.path}")
                if target.exists() and _digest(target.read_bytes()) != item.after_digest:
                    raise RuntimeError(f"Cannot undo because file changed after apply: {item.path}")
                resolved.append((item, target))
            for item, target in resolved:
                if item.before_exists:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    atomic_write_bytes(target, self.artifacts.read(item.before_artifact), mode=target.stat().st_mode & 0o777 if target.exists() else 0o600)
                else:
                    target.unlink(missing_ok=True)
            transaction.status = "undone"
            transaction.undone_at = now_iso()
            atomic_write_json(self.paths.transaction_path(self.session_id, transaction.transaction_id), transaction.to_dict())
            return transaction

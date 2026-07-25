"""Recoverable workspace transactions backing /undo and rewind."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

from agentlab.storage._atomic import atomic_write_bytes, atomic_write_json, durable_unlink, exclusive_lock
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
    after_artifact: str = ""
    after_digest: str = ""
    mode: int = 0o600

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "before_exists": self.before_exists,
            "before_artifact": self.before_artifact,
            "before_digest": self.before_digest,
            "after_exists": self.after_exists,
            "after_artifact": self.after_artifact,
            "after_digest": self.after_digest,
            "mode": self.mode,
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
    run_id: str = ""
    tool_call_id: str = ""
    user_message_id: str = ""
    checkpoint_id: str = ""
    diff_review: dict[str, Any] = field(default_factory=dict)
    files_modified: list[str] = field(default_factory=list)
    external_effects: list[str] = field(default_factory=list)
    error: str = ""
    undo_transaction_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "transaction_id": self.transaction_id,
            "label": self.label,
            "files": [item.to_dict() for item in self.files],
            "status": self.status,
            "originating_entry_id": self.originating_entry_id,
            "created_at": self.created_at,
            "undone_at": self.undone_at,
            "run_id": self.run_id,
            "tool_call_id": self.tool_call_id,
            "user_message_id": self.user_message_id,
            "checkpoint_id": self.checkpoint_id,
            "diff_review": self.diff_review,
            "files_modified": self.files_modified,
            "external_effects": self.external_effects,
            "error": self.error,
            "undo_transaction_id": self.undo_transaction_id,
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
            run_id=str(raw.get("run_id") or ""),
            tool_call_id=str(raw.get("tool_call_id") or ""),
            user_message_id=str(raw.get("user_message_id") or ""),
            checkpoint_id=str(raw.get("checkpoint_id") or ""),
            diff_review=dict(raw.get("diff_review") or {}),
            files_modified=[str(item) for item in raw.get("files_modified", [])],
            external_effects=[str(item) for item in raw.get("external_effects", [])],
            error=str(raw.get("error") or ""),
            undo_transaction_id=str(raw.get("undo_transaction_id") or ""),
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
        run_id: str = "",
        tool_call_id: str = "",
        user_message_id: str = "",
        checkpoint_id: str = "",
        diff_review: dict[str, Any] | None = None,
        files_modified: list[str] | None = None,
        external_effects: list[str] | None = None,
    ) -> Transaction:
        transaction = self.prepare(
            label,
            files,
            originating_entry_id=originating_entry_id,
            run_id=run_id,
            tool_call_id=tool_call_id,
            user_message_id=user_message_id,
            checkpoint_id=checkpoint_id,
            diff_review=diff_review,
            files_modified=files_modified,
            external_effects=external_effects,
        )
        return self.set_status(transaction.transaction_id, "applied")

    def prepare(
        self,
        label: str,
        files: list[dict[str, Any] | TransactionFile],
        *,
        originating_entry_id: str = "",
        run_id: str = "",
        tool_call_id: str = "",
        user_message_id: str = "",
        checkpoint_id: str = "",
        diff_review: dict[str, Any] | None = None,
        files_modified: list[str] | None = None,
        external_effects: list[str] | None = None,
    ) -> Transaction:
        self.assert_writable()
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
            after_content = item.pop("after_content", b"")
            if isinstance(after_content, str):
                after_content = after_content.encode("utf-8")
            after_exists = bool(item.get("after_exists"))
            after_artifact = self.artifacts.put(after_content, display_name=str(item.get("path") or "")) if after_exists else None
            normalized.append(
                TransactionFile(
                    path=str(item.get("path") or ""),
                    before_exists=before_exists,
                    before_artifact=artifact.sha256 if artifact else "",
                    before_digest=str(item.get("before_digest") or item.get("before_hash") or (_digest(before_content) if before_exists else "")),
                    after_exists=after_exists,
                    after_artifact=after_artifact.sha256 if after_artifact else "",
                    after_digest=str(item.get("after_digest") or item.get("after_hash") or ""),
                    mode=int(item.get("mode") or 0o600),
                )
            )
        transaction = Transaction(
            str(uuid4()),
            label,
            normalized,
            status="prepared",
            originating_entry_id=originating_entry_id,
            created_at=now_iso(),
            run_id=run_id,
            tool_call_id=tool_call_id,
            user_message_id=user_message_id,
            checkpoint_id=checkpoint_id,
            diff_review=dict(diff_review or {}),
            files_modified=list(files_modified or [item.path for item in normalized]),
            external_effects=list(external_effects or []),
        )
        with exclusive_lock(self.lock_path):
            atomic_write_json(self.paths.transaction_path(self.session_id, transaction.transaction_id), transaction.to_dict())
        return transaction

    def set_status(self, transaction_id: str, status: str, *, error: str = "") -> Transaction:
        with exclusive_lock(self.lock_path):
            transaction = self.get(transaction_id)
            if transaction is None:
                raise KeyError(f"Transaction not found: {transaction_id}")
            transaction.status = status
            transaction.error = error
            atomic_write_json(self.paths.transaction_path(self.session_id, transaction_id), transaction.to_dict())
            return transaction

    def assert_writable(self) -> None:
        blocked = next((item for item in self.list() if item.status == "recovery_required"), None)
        if blocked is not None:
            raise RuntimeError(f"Workspace writes are blocked by transaction recovery: {blocked.transaction_id}")

    def recovery_required(self) -> list[Transaction]:
        return [item for item in self.list() if item.status == "recovery_required"]

    def resolve_recovery_keep_workspace(self, transaction_id: str) -> Transaction:
        """Safely unblock writes without replacing user-visible workspace data.

        A mixed state may contain external edits. Marking the journal as
        externally resolved preserves the record for audit while deliberately
        making no filesystem change.
        """

        with exclusive_lock(self.lock_path):
            transaction = self.get(transaction_id)
            if transaction is None:
                raise KeyError(f"Transaction not found: {transaction_id}")
            if transaction.status != "recovery_required":
                raise RuntimeError(f"Transaction does not require recovery: {transaction_id}")
            transaction.status = "recovery_abandoned"
            transaction.error = "user kept the current workspace after recovery conflict"
            atomic_write_json(self.paths.transaction_path(self.session_id, transaction_id), transaction.to_dict())
            return transaction

    def recover_pending(self) -> list[Transaction]:
        recovered: list[Transaction] = []
        for transaction in self.list():
            if transaction.status not in {"prepared", "applying"}:
                continue
            if transaction.status == "prepared":
                recovered.append(self.set_status(transaction.transaction_id, "rolled_back"))
                continue
            states: list[str] = []
            for item in transaction.files:
                target = self.paths.assert_within(self.paths.workspace / item.path, self.paths.workspace)
                exists = target.exists()
                digest = _digest(target.read_bytes()) if exists and target.is_file() else ""
                if exists == item.after_exists and (not exists or digest == item.after_digest):
                    states.append("after")
                elif exists == item.before_exists and (not exists or digest == item.before_digest):
                    states.append("before")
                else:
                    states.append("unknown")
            if "unknown" in states:
                recovered.append(self.set_status(transaction.transaction_id, "recovery_required", error="workspace contains an unknown mixed state"))
                continue
            try:
                for item in transaction.files:
                    target = self.paths.assert_within(self.paths.workspace / item.path, self.paths.workspace)
                    if item.after_exists:
                        atomic_write_bytes(target, self.artifacts.read(item.after_artifact), mode=item.mode)
                    else:
                        durable_unlink(target)
                recovered.append(self.set_status(transaction.transaction_id, "applied"))
            except OSError as exc:
                recovered.append(self.set_status(transaction.transaction_id, "recovery_required", error=str(exc)))
        return recovered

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
        return next((item for item in reversed(self.list()) if item.status == "applied" and not item.label.startswith("undo:")), None)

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
            if not transaction.files and transaction.external_effects:
                raise RuntimeError("Cannot undo an environment-only transaction; its external side effects are not rewindable")
            resolved: list[tuple[TransactionFile, Path]] = []
            for item in transaction.files:
                target = self.paths.assert_within(self.paths.workspace / item.path, self.paths.workspace)
                if target.exists() != item.after_exists:
                    raise RuntimeError(f"Cannot undo because file changed after apply: {item.path}")
                if target.exists() and _digest(target.read_bytes()) != item.after_digest:
                    raise RuntimeError(f"Cannot undo because file changed after apply: {item.path}")
                resolved.append((item, target))
            undo_files: list[TransactionFile] = []
            for item, target in resolved:
                current = target.read_bytes() if target.exists() else b""
                current_artifact = self.artifacts.put(current, display_name=item.path) if target.exists() else None
                undo_files.append(
                    TransactionFile(
                        item.path,
                        item.after_exists,
                        current_artifact.sha256 if current_artifact else "",
                        item.after_digest,
                        item.before_exists,
                        item.before_artifact,
                        item.before_digest,
                        item.mode,
                    )
                )
            undo_transaction = Transaction(
                str(uuid4()),
                f"undo:{transaction.label}",
                undo_files,
                status="applying",
                created_at=now_iso(),
                files_modified=[item.path for item in transaction.files],
            )
            atomic_write_json(self.paths.transaction_path(self.session_id, undo_transaction.transaction_id), undo_transaction.to_dict())
            for item, target in resolved:
                if item.before_exists:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    atomic_write_bytes(target, self.artifacts.read(item.before_artifact), mode=item.mode)
                else:
                    durable_unlink(target)
            undo_transaction.status = "applied"
            atomic_write_json(self.paths.transaction_path(self.session_id, undo_transaction.transaction_id), undo_transaction.to_dict())
            transaction.status = "undone"
            transaction.undone_at = now_iso()
            transaction.undo_transaction_id = undo_transaction.transaction_id
            atomic_write_json(self.paths.transaction_path(self.session_id, transaction.transaction_id), transaction.to_dict())
            return transaction

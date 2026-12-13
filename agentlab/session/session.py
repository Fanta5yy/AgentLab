"""Runtime composition over independent session stores for v11 sessions.

This object owns no snapshot format.  It coordinates storage services for one
top-level session (or one child transcript) and projects durable entries for the
agent loop and TUI.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any
from uuid import uuid4

from agentlab.core.goal import GoalState, GoalVerdict
from agentlab.core.models import AgentEvent, AgentRunRecord, AgentWorkerStatus
from agentlab.session import changes, compaction, coordination, ledger, rewind
from agentlab.session.models import (
    SESSION_SCHEMA_VERSION,
    ApplyTransactionFile,
    ApplyTransactionRecord,
    CompactionRecord,
    PlanState,
    RewindCandidate,
    RunDiffSummary,
    SessionEvent,
    estimate_tokens,
)
from agentlab.session.state import RuntimeStateSnapshot, TeamMailboxMessage, TeamState
from agentlab.storage import (
    ArtifactStore,
    Checkpoint,
    CheckpointStore,
    PlanDocument,
    PlanStore,
    SessionCatalog,
    StoragePaths,
    TaskStore,
    TransactionStore,
    TranscriptIntegrityError,
    TranscriptReader,
    TranscriptWriter,
    now_iso,
)
from agentlab.storage.subagents import SubagentStore
from agentlab.storage.transcript import LEGACY_SCHEMA_VERSIONS
from agentlab.workspace.mutations import (
    FileSnapshot,
    PreparedMutation,
)


class SessionRuntime:
    """Compose Session v11 storage services without recreating a persistence god object."""

    RUN_LEDGER_EVENTS = frozenset(
        {
            "run_started",
            "provider_attempt_started",
            "provider_attempt_finished",
            "tool_step_started",
            "tool_step_finished",
            "goal_continuation",
            "goal_evaluation",
            "run_auto_continued",
            "run_paused",
            "run_finished",
            "run_interrupted",
            "run_ledger_checkpoint",
        }
    )

    def __init__(
        self,
        cwd: Path,
        session_id: str | None = None,
        *,
        storage_home: Path | None = None,
        hosted: bool = False,
        transcript_path: Path | None = None,
        task_list_id: str | None = None,
        parent_session_id: str = "",
        provider: str = "",
        model: str = "",
        model_connection_id: str = "",
    ) -> None:
        self.cwd = cwd.resolve()
        self.paths = StoragePaths(self.cwd, home=storage_home, hosted=hosted)
        self.paths.ensure_roots()
        self.session_id = session_id or str(uuid4())
        self.task_list_id = task_list_id or self.session_id
        self.parent_session_id = parent_session_id
        self.provider_name = provider
        self.model_name = model
        self.model_connection_id = model_connection_id
        self.transcript_path = transcript_path or self.paths.transcript_path(self.session_id)
        existing_transcript = self.transcript_path.exists()
        if session_id and transcript_path is None and not self.transcript_path.exists():
            raise FileNotFoundError(f"Session not found: {session_id}")
        self.writer = TranscriptWriter(
            self.transcript_path,
            self.session_id,
            workspace=str(self.cwd),
            task_list_id=self.task_list_id,
            provider=provider,
            model=model,
            model_connection_id=model_connection_id,
            create=True,
        )
        try:
            self._open_services(existing_transcript, parent_session_id)
        except BaseException:
            if hasattr(self, "shell_jobs"):
                self.shell_jobs.release()
            self.writer.close()
            raise

    def _open_services(self, existing_transcript: bool, parent_session_id: str) -> None:
        self.reader = TranscriptReader(self.transcript_path, self.session_id)
        header = next(self.reader.iter_entries(repair=True), None)
        if header is None:
            raise TranscriptIntegrityError("Session transcript is empty")
        header_workspace = Path(str(header.payload.get("workspace") or "")).resolve(strict=False)
        if header_workspace != self.cwd:
            raise TranscriptIntegrityError("Session workspace does not match the current project")
        self.task_list_id = str(header.payload.get("task_list_id") or self.task_list_id)
        self.provider_name = str(header.payload.get("provider") or self.provider_name)
        self.model_name = str(header.payload.get("model") or self.model_name)
        self.model_connection_id = str(header.payload.get("model_connection_id") or self.model_connection_id)
        self.path = self.transcript_path
        self.session_dir = self.paths.session_root(parent_session_id or self.session_id)
        self.session_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            self.session_dir.chmod(0o700)
        except OSError:
            pass
        self.tasks = TaskStore(self.paths, self.task_list_id)
        self.plans = PlanStore(self.paths)
        self.artifacts = ArtifactStore(self.paths, parent_session_id or self.session_id)
        from agentlab.shell.environment import ShellEnvironmentSnapshot

        self.shell_environment = ShellEnvironmentSnapshot.for_session(self)
        self.transactions = TransactionStore(self.paths, parent_session_id or self.session_id, self.artifacts)
        self.checkpoints = CheckpointStore(self.paths, parent_session_id or self.session_id, self.artifacts)
        self.active_checkpoint_id = self.checkpoints.current_checkpoint_id
        self.subagents = SubagentStore(self.paths, parent_session_id or self.session_id)
        self.shell_cwd = self._restore_shell_cwd()
        from agentlab.shell.jobs import ShellJobManager

        self.shell_jobs = ShellJobManager.for_session(self)
        self.transactions.recover_pending()
        if existing_transcript:
            ledger.repair_interrupted_tool_uses(self)
            ledger.repair_interrupted_runs(self)
            if not parent_session_id:
                self.mark_active_agents_interrupted()

    @property
    def schema_version(self) -> int:
        return SESSION_SCHEMA_VERSION

    @classmethod
    def list_sessions(cls, cwd: Path, *, storage_home: Path | None = None) -> list[str]:
        return [item.session_id for item in SessionCatalog(StoragePaths(cwd, home=storage_home)).list()]

    @classmethod
    def list_session_summaries(cls, cwd: Path, *, storage_home: Path | None = None):
        return SessionCatalog(StoragePaths(cwd, home=storage_home)).list()

    @classmethod
    def view_legacy_session(cls, cwd: Path, session_id: str, *, storage_home: Path | None = None) -> list[SessionEvent]:
        """Read a legacy transcript for display without acquiring a writer lock."""

        paths = StoragePaths(cwd, home=storage_home)
        reader = TranscriptReader(paths.transcript_path(session_id), session_id)
        entries = reader.read_all(repair=False)
        if not entries or entries[0].schema_version not in LEGACY_SCHEMA_VERSIONS:
            raise ValueError("Session is not a legacy transcript")
        events: list[SessionEvent] = []
        for entry in entries:
            if entry.type == "session_start":
                continue
            event_type = entry.type
            payload = dict(entry.payload)
            if entry.type == "session_metadata" and payload.get("kind"):
                event_type = str(payload.pop("kind"))
            events.append(SessionEvent(event_type, payload, entry.timestamp, entry.entry_id))
        return events

    def append(self, event_type: str, payload: dict[str, Any], *, force_fsync: bool = False) -> SessionEvent:
        data = dict(payload)
        # Model selection is session metadata, not a new transcript record
        # family. Normalize callers from the early implementation so one bad
        # slash command cannot poison the transcript writer.
        if event_type == "model_selection":
            event_type = "session_metadata"
            data = {"kind": "model_selection", **data}
        entry = self.writer.append(event_type, data, force_fsync=force_fsync)
        projected_type = str(data.get("kind") or event_type)
        return SessionEvent(projected_type, data, entry.timestamp, entry.entry_id)

    def append_message(self, payload: dict[str, Any], *, force_fsync: bool = False) -> SessionEvent:
        message = dict(payload)
        message.setdefault("id", str(uuid4()))
        message.setdefault("created_at", now_iso())
        message.setdefault("metadata", {})
        message.setdefault("estimated_tokens", estimate_tokens(str(message.get("content") or "")))
        message.setdefault("content_blocks", self._content_blocks(message))
        return self.append("message", message, force_fsync=force_fsync)

    def _restore_shell_cwd(self) -> Path:
        candidate = self.cwd
        for entry in self.reader.active_entries(repair=True):
            if entry.type == "shell_cwd_changed" and entry.payload.get("cwd"):
                candidate = Path(str(entry.payload["cwd"])).resolve(strict=False)
        return candidate if candidate.exists() and candidate.is_dir() else self.cwd

    def set_shell_cwd(self, cwd: Path, *, run_id: str = "", tool_call_id: str = "") -> SessionEvent | None:
        resolved = cwd.resolve(strict=False)
        if resolved == self.shell_cwd:
            return None
        self.shell_cwd = resolved
        return self.append(
            "shell_cwd_changed",
            {"cwd": str(resolved), "run_id": run_id, "tool_call_id": tool_call_id},
            force_fsync=True,
        )

    def create_checkpoint(self, message: SessionEvent, *, permission_mode: str) -> Checkpoint:
        """Create the lightweight code baseline that precedes one user turn."""

        plan = self.latest_plan()
        plan_state = (
            {
                "slug": plan.slug,
                "status": plan.status,
                "markdown": plan.markdown,
                "sha256": plan.sha256,
            }
            if plan
            else {}
        )
        checkpoint = self.checkpoints.create(
            message_id=str(message.payload.get("id") or ""),
            entry_id=message.entry_id,
            permission_mode=permission_mode,
            task_state=[task.to_dict() for task in self.tasks.list()],
            plan_state=plan_state,
            goal_state=self.current_goal().to_dict() if self.current_goal() else {},
        )
        self.active_checkpoint_id = checkpoint.checkpoint_id
        self.writer.append(
            "checkpoint_created",
            {
                "checkpoint_id": checkpoint.checkpoint_id,
                "message_id": checkpoint.message_id,
                "message_entry_id": checkpoint.entry_id,
                "parent_checkpoint_id": checkpoint.parent_checkpoint_id,
                "permission_mode": checkpoint.permission_mode,
            },
            force_fsync=True,
        )
        return checkpoint

    def capture_checkpoint_before(self, snapshots: list[FileSnapshot]) -> None:
        checkpoint = self.checkpoints.capture_before(self.active_checkpoint_id, snapshots)
        if checkpoint is not None:
            self.writer.append(
                "checkpoint_updated",
                {"checkpoint_id": checkpoint.checkpoint_id, "files": [item.version.path for item in snapshots]},
                force_fsync=True,
            )

    def finalize_checkpoint(self, checkpoint_id: str) -> Checkpoint | None:
        """Persist the tracked end state for a completed, failed, or cancelled turn."""

        checkpoint = self.checkpoints.finalize(checkpoint_id)
        if checkpoint is not None:
            self.writer.append(
                "checkpoint_updated",
                {
                    "checkpoint_id": checkpoint.checkpoint_id,
                    "finalized_at": checkpoint.finalized_at,
                    "end_manifest": True,
                },
                force_fsync=True,
            )
        return checkpoint

    def workspace_transaction_committed(
        self, transaction, plan: PreparedMutation, after_snapshots: list[FileSnapshot]
    ) -> None:
        self.checkpoints.update_head(after_snapshots)
        entry = self.writer.append(
            "transaction_event",
            {
                "event": "workspace_change_committed",
                "transaction_id": transaction.transaction_id,
                "label": transaction.label,
                "run_id": plan.run_id,
                "tool_call_id": plan.tool_call_id,
                "checkpoint_id": self.active_checkpoint_id,
                "files_modified": plan.files_modified,
                "diff_review": plan.diff_review.to_payload(),
            },
            force_fsync=True,
        )
        self.transactions.set_originating_entry(transaction.transaction_id, entry.entry_id)

    def workspace_shell_transaction_committed(
        self, transaction, after_snapshots: list[FileSnapshot], review: dict | object
    ) -> None:
        self.checkpoints.update_head(after_snapshots)
        payload = review.to_payload() if hasattr(review, "to_payload") else dict(review or {})
        entry = self.writer.append(
            "transaction_event",
            {
                "event": "workspace_change_committed",
                "transaction_id": transaction.transaction_id,
                "label": transaction.label,
                "run_id": transaction.run_id,
                "tool_call_id": transaction.tool_call_id,
                "checkpoint_id": self.active_checkpoint_id,
                "files_modified": transaction.files_modified,
                "diff_review": payload,
                "shell": True,
            },
            force_fsync=True,
        )
        self.transactions.set_originating_entry(transaction.transaction_id, entry.entry_id)

    def list_checkpoints(self) -> list[Checkpoint]:
        return self.checkpoints.list()

    def list_rewind_candidates(self) -> list[RewindCandidate]:
        return rewind.list_rewind_candidates(self)

    def recovery_required_transactions(self):
        return self.transactions.recovery_required()

    def resolve_recovery_keep_workspace(self, transaction_id: str):
        transaction = self.transactions.resolve_recovery_keep_workspace(transaction_id)
        self.writer.append(
            "transaction_event",
            {
                "event": "workspace_recovery_resolved",
                "transaction_id": transaction.transaction_id,
                "files_modified": [item.path for item in transaction.files],
                "resolution": "keep_workspace",
            },
            force_fsync=True,
        )
        return transaction

    def checkpoint_for_message(self, message_id: str) -> Checkpoint | None:
        return next(
            (item for item in self.checkpoints.list() if item.message_id == message_id or item.entry_id == message_id),
            None,
        )

    def rewind_preview(self, checkpoint_id: str) -> dict[str, Any]:
        return rewind.rewind_preview(self, checkpoint_id)

    def rewind_checkpoint(
        self, checkpoint_id: str, *, restore_code: bool, restore_conversation: bool
    ) -> dict[str, Any]:
        return rewind.rewind_checkpoint(
            self, checkpoint_id, restore_code=restore_code, restore_conversation=restore_conversation
        )

    @staticmethod
    def _content_blocks(message: dict[str, Any]) -> list[dict[str, Any]]:
        blocks: list[dict[str, Any]] = []
        metadata = message.get("metadata") or {}
        for block in metadata.get("content_blocks") or []:
            if isinstance(block, dict):
                blocks.append(dict(block))
        content = message.get("content")
        if content not in {None, ""}:
            if message.get("role") == "tool":
                blocks.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": str(message.get("tool_call_id") or ""),
                        "content": str(content),
                        "is_error": bool(message.get("metadata", {}).get("is_error")),
                    }
                )
            else:
                blocks.append({"type": "text", "text": str(content)})
        for raw in message.get("tool_calls", []) or []:
            function = dict(raw.get("function") or {})
            arguments = function.get("arguments") or {}
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    arguments = {"raw": arguments}
            blocks.append(
                {
                    "type": "tool_use",
                    "id": str(raw.get("id") or ""),
                    "name": str(function.get("name") or ""),
                    "input": dict(arguments) if isinstance(arguments, dict) else {"value": arguments},
                }
            )
        return blocks

    def run_ledger_snapshot(self, turn_id: str = "") -> dict[str, Any]:
        return ledger.run_ledger_snapshot(self, turn_id)

    def append_runtime_event(self, event: AgentEvent) -> SessionEvent:
        data = {"kind": "runtime_event", **event.to_record()}
        entry = self.writer.append("session_metadata", data)
        return SessionEvent("runtime_event", data, entry.timestamp, entry.entry_id)

    def append_run_ledger_event(
        self,
        event: str,
        payload: dict[str, Any] | None = None,
        *,
        force_fsync: bool = True,
    ) -> SessionEvent:
        """Persist a v11 run-ledger fact as a first-class transcript entry."""

        event = str(event or "").strip()
        if event not in self.RUN_LEDGER_EVENTS:
            raise ValueError(f"Unsupported run ledger event: {event}")
        data = {"schema_version": SESSION_SCHEMA_VERSION, "event": event, **dict(payload or {})}
        entry = self.writer.append(event, data, force_fsync=force_fsync)
        return SessionEvent(event, data, entry.timestamp, entry.entry_id)

    def append_ui_event(self, payload: dict[str, Any]) -> SessionEvent:
        data = {"kind": "ui_event", **dict(payload)}
        entry = self.writer.append("session_metadata", data)
        return SessionEvent("ui_event", data, entry.timestamp, entry.entry_id)

    def append_steer_event(self, payload: dict[str, Any]) -> SessionEvent:
        data = dict(payload)
        data.setdefault("steer_id", f"steer-{uuid4().hex[:10]}")
        data.setdefault("status", "queued")
        stored = {"kind": "steer_event", **data}
        entry = self.writer.append("session_metadata", stored)
        return SessionEvent("steer_event", data, entry.timestamp, entry.entry_id)

    def pending_steers(self, run_id: str = "") -> list[dict[str, Any]]:
        state: dict[str, dict[str, Any]] = {}
        order: list[str] = []
        for event in self.load():
            if event.type != "steer_event":
                continue
            steer_id = str(event.payload.get("steer_id") or "")
            if steer_id not in state:
                order.append(steer_id)
            state[steer_id] = dict(event.payload)
        return [state[item] for item in order if state[item].get("status") == "queued"
                and (not self.paths.hosted or not run_id or state[item].get("run_id") == run_id)]

    def append_session_meta(self, payload: dict[str, Any], *, force_fsync: bool = False) -> SessionEvent:
        return self.append("session_metadata", payload, force_fsync=force_fsync)

    def set_title(self, title: str) -> SessionEvent:
        title = " ".join(title.split()).strip()
        if not title:
            raise ValueError("Session title cannot be empty")
        entry = self.writer.append("session_metadata", {"title": title}, force_fsync=True)
        return SessionEvent("session_meta", {"title": title}, entry.timestamp, entry.entry_id)

    def title(self) -> str:
        latest = ""
        for entry in self.reader.active_entries(repair=True):
            if entry.type == "session_metadata" and entry.payload.get("title"):
                latest = str(entry.payload["title"])
        if latest:
            return latest
        return next((str(item.get("content") or "") for item in self.messages() if item.get("role") == "user"), "")

    def append_compaction(self, payload: dict[str, Any]) -> SessionEvent:
        return compaction.append_compaction(self, payload)

    def append_context_injection(self, payload: dict[str, Any]) -> SessionEvent:
        """Persist hook-owned context without fabricating a conversation turn."""

        content = str(payload.get("content") or "").strip()
        if not content:
            raise ValueError("Context injection content cannot be empty")
        data = {
            "role": str(payload.get("role") or "system"),
            "content": content,
            "metadata": {
                **dict(payload.get("metadata") or {}),
                "synthetic": True,
                "source": str((payload.get("metadata") or {}).get("source") or "post_compact_hook"),
            },
        }
        entry = self.writer.append("context_injection", data, force_fsync=True)
        return SessionEvent("context_injection", data, entry.timestamp, entry.entry_id)

    def messages(self) -> list[dict[str, Any]]:
        return self.reader.messages(repair=True)

    def active_messages_after_compaction(self) -> list[dict[str, Any]]:
        return [dict(entry.payload) for entry in self.reader.active_entries(repair=True) if entry.type == "message"]

    def latest_compaction(self) -> CompactionRecord | None:
        entry = next(
            (item for item in reversed(self.reader.logical_entries(repair=True)) if item.type == "compact_boundary"),
            None,
        )
        return compaction.decode_record(self, entry) if entry else None

    def list_compactions(self) -> list[CompactionRecord]:
        return [
            compaction.decode_record(self, entry)
            for entry in self.reader.logical_entries(repair=True)
            if entry.type == "compact_boundary"
        ]

    def list_microcompactions(self) -> list[dict[str, Any]]:
        return [
            dict(entry.payload)
            for entry in self.reader.logical_entries(repair=True)
            if entry.type == "microcompact_boundary"
        ]

    def get_compaction(self, compaction_id: str) -> CompactionRecord | None:
        return next((item for item in self.list_compactions() if item.compaction_id == compaction_id), None)

    def record_compaction_restore(
        self,
        compaction_id: str,
        warnings: list[str],
        *,
        metadata: dict[str, Any] | None = None,
        usage: dict[str, Any] | None = None,
        restored_sources: list[str] | None = None,
    ) -> SessionEvent:
        """Durably record post-boundary restore diagnostics without rewriting history."""

        data = {
            "kind": "compact_restore",
            "compaction_id": str(compaction_id),
            "restore_failed": bool(warnings),
            "restore_warnings": list(dict.fromkeys(str(item) for item in warnings if item)),
            "metadata": dict(metadata or {}),
            "usage": dict(usage or {}),
            "restored_sources": list(restored_sources or []),
        }
        entry = self.writer.append("session_metadata", data, force_fsync=True)
        return SessionEvent("compact_restore", data, entry.timestamp, entry.entry_id)

    def load(self) -> list[SessionEvent]:
        active = self.reader.active_entries(repair=True)
        # Pre-fix rewinds anchored the new branch at the selected user message's
        # parent. Because a live user message parents to its own run_started
        # header, that orphaned run_started stayed on the active lineage and
        # replayed as a ghost user row. Skip any run_started that is the direct
        # parent of a durable rewind_event.
        orphaned_run_headers = {entry.parent_id for entry in active if entry.type == "rewind_event" and entry.parent_id}
        projected: list[SessionEvent] = []
        for entry in active:
            if entry.type == "session_start":
                continue
            if (
                entry.type == "session_metadata"
                and str(entry.payload.get("kind") or "") == "runtime_event"
                and str(entry.payload.get("event") or "") == "run_started"
                and entry.entry_id in orphaned_run_headers
            ):
                continue
            event_type = entry.type
            payload = dict(entry.payload)
            if entry.type == "session_metadata" and payload.get("kind"):
                event_type = str(payload.pop("kind"))
            projected.append(SessionEvent(event_type, payload, entry.timestamp, entry.entry_id))
        return projected

    def load_runtime_events(self) -> list[AgentEvent]:
        events: list[AgentEvent] = []
        for event in self.load():
            if event.type == "runtime_event":
                events.append(
                    AgentEvent(
                        str(event.payload.get("event") or ""),
                        str(event.payload.get("run_id") or ""),
                        {key: value for key, value in event.payload.items() if key not in {"event", "run_id"}},
                    )
                )
            elif event.type in self.RUN_LEDGER_EVENTS:
                events.append(
                    AgentEvent(
                        str(event.payload.get("event") or event.type),
                        str(event.payload.get("run_id") or ""),
                        {key: value for key, value in event.payload.items() if key not in {"event", "run_id"}},
                    )
                )
        return events

    def consecutive_auto_compaction_failures(self) -> int:
        """Return the current durable automatic-compact failure streak.

        A successful full compact, a manual compact, or a non-compaction event
        does not erase historical audit events; only the latest relevant
        compact outcome controls the automatic circuit breaker.
        """

        failures = 0
        for entry in reversed(self.reader.logical_entries(repair=True)):
            if entry.type != "session_metadata" or entry.payload.get("kind") != "runtime_event":
                continue
            event = str(entry.payload.get("event") or "")
            trigger = str(entry.payload.get("initiation") or entry.payload.get("trigger") or "")
            if event == "full_compact_end":
                return 0
            if event != "compact_failed":
                continue
            if trigger == "manual":
                return failures
            failures += 1
        return failures

    def latest_context_summary(self) -> str:
        compact = self.latest_compaction()
        return compact.summary if compact else ""

    def enter_plan_mode(self) -> PlanState:
        current = self.latest_plan()
        if current and current.status in {"entered", "rejected"}:
            return current
        document = self.plans.read(current.slug) if current and current.status == "suspended" else self.plans.create()
        entry = self.writer.append(
            "plan_state", {"state": "entered", "slug": document.slug, "sha256": document.sha256}, force_fsync=True
        )
        return PlanState(document.slug, "entered", document.markdown, document.sha256, updated_at=entry.timestamp)

    def suspend_plan_mode(self) -> PlanState | None:
        """Retain an unapproved draft without claiming plan mode is active."""

        current = self.latest_plan()
        if current is None or current.status not in {"entered", "rejected"}:
            return current
        entry = self.writer.append(
            "plan_state",
            {"state": "suspended", "slug": current.slug, "sha256": current.sha256},
            force_fsync=True,
        )
        return PlanState(current.slug, "suspended", current.markdown, current.sha256, updated_at=entry.timestamp)

    def review_plan(
        self, *, approved: bool, feedback: str = "", expected: PlanDocument | None = None
    ) -> PlanState:
        current = self.latest_plan()
        if current is None or current.status not in {"entered", "rejected"}:
            raise RuntimeError("Plan mode is not active")
        document = self.plans.read(current.slug)
        if expected is not None and (document.slug, document.sha256) != (expected.slug, expected.sha256):
            raise ValueError("Plan changed during review. Review the updated plan before proceeding.")
        if not document.markdown.strip():
            raise ValueError("Plan file is empty")
        state = "approved" if approved else "rejected"
        payload = {
            "state": state,
            "slug": document.slug,
            "sha256": document.sha256,
            "feedback": feedback,
            "markdown": document.markdown,
        }
        sealed = self.plans.seal(document.slug) if approved else None
        try:
            if sealed is not None and sealed.sha256 != document.sha256:
                raise ValueError("Plan changed while sealing. Review the updated plan before proceeding.")
            entry = self.writer.append("plan_state", payload, force_fsync=True)
        except BaseException:
            if approved:
                self.plans.unseal(document.slug)
            raise
        return PlanState(
            document.slug,
            state,
            document.markdown,
            document.sha256,
            feedback,
            entry.entry_id if approved else "",
            entry.timestamp,
        )

    def latest_plan(self) -> PlanState | None:
        entry = self.reader.latest_of_type("plan_state", repair=True)
        if entry is None:
            return None
        slug = str(entry.payload.get("slug") or "")
        status = str(entry.payload.get("state") or "entered")
        expected_digest = str(entry.payload.get("sha256") or "")
        durable_markdown = str(entry.payload.get("markdown") or "")
        warning = ""
        if status in {"entered", "rejected", "suspended"}:
            try:
                document = self.plans.read(slug)
            except FileNotFoundError as exc:
                raise RuntimeError(f"Active plan draft is missing and cannot be recovered: {slug}") from exc
            markdown = document.markdown
            digest = document.sha256
        else:
            if not durable_markdown.strip():
                raise RuntimeError(f"Approved plan transcript content is missing: {slug}")
            markdown = durable_markdown
            digest = expected_digest or hashlib.sha256(markdown.encode("utf-8")).hexdigest()
            try:
                document = self.plans.read(slug)
                if document.sha256 != digest:
                    warning = f"Approved plan file hash mismatch for {slug}; using transcript content."
            except FileNotFoundError:
                warning = f"Approved plan file is missing for {slug}; using transcript content."
        return PlanState(
            slug,
            status,
            markdown,
            digest,
            str(entry.payload.get("feedback") or ""),
            entry.entry_id if status == "approved" else "",
            entry.timestamp,
            warning,
        )

    def latest_approved_plan(self) -> PlanState | None:
        plan = self.latest_plan()
        return plan if plan and plan.status == "approved" else None

    def append_plan_reference(self) -> SessionEvent | None:
        plan = self.latest_plan()
        if plan is None:
            return None
        entry = self.writer.append(
            "plan_file_reference",
            {
                "slug": plan.slug,
                "state": plan.status,
                "sha256": plan.sha256,
                "approved_entry_id": plan.approved_entry_id,
            },
            force_fsync=True,
        )
        return SessionEvent("plan_file_reference", dict(entry.payload), entry.timestamp, entry.entry_id)

    def append_task_reminder(self, *, reason: str) -> SessionEvent | None:
        tasks = self.tasks.reminder()
        if not tasks:
            return None
        entry = self.writer.append("task_reminder", {"reason": reason, "tasks": tasks}, force_fsync=True)
        return SessionEvent("task_reminder", dict(entry.payload), entry.timestamp, entry.entry_id)

    def current_goal(self) -> GoalState | None:
        return coordination.current_goal(self)

    def set_goal(self, condition: str) -> GoalState:
        return coordination.set_goal(self, condition)

    def clear_goal(self, *, error: bool = False, reason: str = "") -> GoalState | None:
        return coordination.clear_goal(self, error=error, reason=reason)

    def record_goal_evaluation(
        self,
        state: GoalState,
        verdict: GoalVerdict,
        reason: str = "",
        *,
        usage: dict[str, Any] | None = None,
        turn_id: str = "",
        run_id: str = "",
        goal_evaluation_id: str = "",
    ) -> SessionEvent:
        return coordination.record_goal_evaluation(
            self,
            state,
            verdict,
            reason,
            usage=usage,
            turn_id=turn_id,
            run_id=run_id,
            goal_evaluation_id=goal_evaluation_id,
        )

    def record_goal_checkin(self, state: GoalState, reason: str = "background") -> SessionEvent:
        return coordination.record_goal_checkin(self, state, reason)

    def maybe_goal_checkin(self, elapsed_minutes: float, *, reason: str = "background") -> GoalState | None:
        return coordination.maybe_goal_checkin(self, elapsed_minutes, reason=reason)

    def runtime_state_snapshot(self) -> RuntimeStateSnapshot:
        return coordination.runtime_state_snapshot(self)

    def current_team(self) -> TeamState | None:
        return coordination.current_team(self)

    def enable_team(self, leader_agent_id: str) -> TeamState:
        return coordination.enable_team(self, leader_agent_id)

    def update_team_members(self, team: TeamState, member_ids: list[str]) -> TeamState:
        return coordination.update_team_members(self, team, member_ids)

    def send_team_message(self, payload: TeamMailboxMessage | dict[str, Any]) -> TeamMailboxMessage:
        return coordination.send_team_message(self, payload)

    def team_messages(self, recipient_id: str = "") -> list[TeamMailboxMessage]:
        return coordination.team_messages(self, recipient_id)

    def ensure_task_reminder(self) -> None:
        if not self.tasks.reminder():
            return
        entries = list(self.reader.active_entries(repair=True))
        latest_reminder = max((entry.seq for entry in entries if entry.type == "task_reminder"), default=-1)
        latest_boundary = max((entry.seq for entry in entries if entry.type == "compact_boundary"), default=-1)
        latest_task_event = max(
            (
                entry.seq
                for entry in entries
                if entry.type in {"task_created", "task_updated", "task_claimed", "task_deleted"}
                or (entry.type == "session_metadata" and entry.payload.get("kind") == "task_event")
            ),
            default=-1,
        )
        anchor = max(latest_reminder, latest_task_event)
        turns = sum(
            1
            for entry in entries
            if entry.seq > anchor and entry.type == "message" and entry.payload.get("role") == "assistant"
        )
        if latest_reminder < 0 or latest_boundary > latest_reminder or turns >= 10:
            self.append_task_reminder(reason="resume" if latest_reminder < 0 else "periodic")

    def context_injections(self) -> list[dict[str, Any]]:
        return compaction.context_injections(self)

    def write_tool_result_artifact(
        self, *, tool_call_id: str, tool_name: str, content: str, metadata: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        ref = self.artifacts.put(
            content.encode("utf-8"), media_type="text/plain", display_name=f"{tool_name}-{tool_call_id}.txt"
        )
        return {
            "artifact_ref": f"artifacts/{ref.sha256}",
            "tool_result_path": f"artifacts/{ref.sha256}",
            "artifact": ref.to_dict(),
            **dict(metadata or {}),
        }

    def record_apply_transaction(self, label: str, files: list[ApplyTransactionFile]) -> str:
        transaction = self.transactions.record(label, [asdict(item) for item in files])
        entry = self.writer.append(
            "transaction_event",
            {"event": "applied", "transaction_id": transaction.transaction_id, "label": label},
            force_fsync=True,
        )
        self.transactions.set_originating_entry(transaction.transaction_id, entry.entry_id)
        return transaction.transaction_id

    def latest_apply_transaction(self) -> ApplyTransactionRecord | None:
        transaction = self.transactions.latest_applied()
        return changes.transaction_record(self, transaction) if transaction else None

    def list_run_diff_summaries(self) -> list[RunDiffSummary]:
        return changes.list_run_diff_summaries(self)

    def run_diff(self, run_id: str) -> dict[str, Any] | None:
        return changes.run_diff(self, run_id)

    def latest_run_diff(self) -> dict[str, Any] | None:
        return changes.latest_run_diff(self)

    def get_apply_transaction(self, transaction_id: str) -> ApplyTransactionRecord | None:
        return changes.get_apply_transaction(self, transaction_id)

    def undo_apply_transaction(self, transaction_id: str) -> ApplyTransactionRecord:
        return changes.undo_apply_transaction(self, transaction_id)

    def upsert_agent_record(self, record: AgentRunRecord | dict[str, Any]) -> AgentRunRecord:
        value = record if isinstance(record, AgentRunRecord) else AgentRunRecord.from_payload(record)
        existing = self.subagents.get_meta(value.agent_id)
        payload = value.to_dict()
        if existing and not payload.get("started_at"):
            payload["started_at"] = existing.get("started_at", "")
        payload["started_at"] = payload.get("started_at") or now_iso()
        if value.status in {
            AgentWorkerStatus.COMPLETED,
            AgentWorkerStatus.BLOCKED,
            AgentWorkerStatus.FAILED,
            AgentWorkerStatus.CANCELLED,
            AgentWorkerStatus.INTERRUPTED,
        }:
            payload["completed_at"] = payload.get("completed_at") or now_iso()
        elif value.status in {
            AgentWorkerStatus.QUEUED,
            AgentWorkerStatus.RUNNING,
            AgentWorkerStatus.WAITING_PERMISSION,
            AgentWorkerStatus.IDLE,
        }:
            payload["completed_at"] = ""
        saved = self.subagents.put_meta(value.agent_id, payload)
        self.writer.append(
            "subagent_event", {"event": "updated", "agent_id": value.agent_id, "status": saved.get("status")}
        )
        return AgentRunRecord.from_payload(saved)

    def update_agent_record(self, agent_id: str, **updates: Any) -> AgentRunRecord | None:
        existing = self.get_agent(agent_id)
        if existing is None:
            return None
        payload = existing.to_dict()
        payload.update(updates)
        return self.upsert_agent_record(payload)

    def latest_agents(self) -> list[AgentRunRecord]:
        return [AgentRunRecord.from_payload(item) for item in self.subagents.list_meta()]

    def get_agent(self, agent_id: str) -> AgentRunRecord | None:
        payload = self.subagents.get_meta(agent_id)
        return AgentRunRecord.from_payload(payload) if payload else None

    def mark_active_agents_interrupted(self) -> list[AgentRunRecord]:
        records = [AgentRunRecord.from_payload(item) for item in self.subagents.mark_stale_interrupted()]
        for record in records:
            self.writer.append(
                "subagent_event",
                {"event": "interrupted", "agent_id": record.agent_id, "status": record.status.value},
                force_fsync=True,
            )
        return records

    def agent_store(self, agent_id: str) -> "SessionRuntime":
        root = self.paths.session_root(self.parent_session_id or self.session_id) / "subagents"
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            root.chmod(0o700)
        except OSError:
            pass
        return SessionRuntime(
            self.cwd,
            agent_id,
            storage_home=self.paths.home,
            transcript_path=root / f"{agent_id}.jsonl",
            task_list_id=self.task_list_id,
            parent_session_id=self.parent_session_id or self.session_id,
            provider=self.provider_name,
            model=self.model_name,
        )

    def subagent_store(self, agent_id: str) -> "SessionRuntime":
        return self.agent_store(agent_id)

    def close(self) -> None:
        self.shell_jobs.terminate_all_now()
        self.shell_jobs.release()
        self.writer.close()

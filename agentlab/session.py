"""Session persistence, apply transactions, and legacy rewind metadata."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from agentlab.config import DEFAULT_SESSION_DIR, TOOL_RESULT_TOKEN_LIMIT
from agentlab.core.models import (
    AgentRunRecord,
    AgentWorkerStatus,
    AgentEvent,
    PlanArtifact,
    PlanDecision,
    PlanStatus,
    TaskEvidence,
    TaskExecutionHint,
    TaskItem,
    TaskStatus,
)

TRANSCRIPT_FILE = "transcript.jsonl"
SESSION_FILE = "session.json"
TASKS_FILE = "tasks.json"
PLANS_DIR = "plans"
PLANS_FILE = "plans.json"
CHECKPOINT_DIR = "checkpoints"
APPLY_TRANSACTION_DIR = "apply-transactions"
AGENTS_DIR = "agents"
AGENTS_FILE = "agents.json"
TOOL_RESULTS_DIR = "tool-results"
SESSION_SCHEMA_VERSION = 3
TASK_SNAPSHOT_SCHEMA_VERSION = 1
PLAN_SNAPSHOT_SCHEMA_VERSION = 1
AGENT_SNAPSHOT_SCHEMA_VERSION = 1
TOOL_RESULT_SPILL_CHAR_LIMIT = TOOL_RESULT_TOKEN_LIMIT * 4
ACTIVE_PLAN_STATUSES = {PlanStatus.PROPOSED, PlanStatus.APPROVED, PlanStatus.FEEDBACK}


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


@dataclass(slots=True)
class ApplyTransactionFile:
    path: str
    before_exists: bool
    before_content: str = ""
    before_hash: str = ""
    after_exists: bool = False
    after_content: str = ""
    after_hash: str = ""


@dataclass(slots=True)
class ApplyTransactionRecord:
    transaction_id: str
    label: str
    files: list[ApplyTransactionFile]
    created_at: str


@dataclass(slots=True)
class SessionSummary:
    session_id: str
    title: str
    created_at: str
    updated_at: str
    event_count: int
    fallback_summary: str = ""
    schema_version: int = 0
    is_legacy: bool = False


@dataclass(slots=True)
class CompactionRecord:
    compaction_id: str
    strategy: str
    focus: str
    summary: str
    summary_markdown: str = ""
    recent_tail: str = ""
    trigger_reason: str = ""
    phase: str = ""
    source_message_ids: list[str] = field(default_factory=list)
    retained_message_ids: list[str] = field(default_factory=list)
    cleared_tool_results: list[str] = field(default_factory=list)
    before_chars: int = 0
    after_chars: int = 0
    before_tokens: int = 0
    after_tokens: int = 0
    active_tokens_before: int = 0
    active_tokens_after: int = 0
    model_context_window_tokens: int = 0
    target_tokens: int = 0
    compaction_usage: dict[str, Any] = field(default_factory=dict)
    quality_warnings: list[str] = field(default_factory=list)
    provider_items: list[dict[str, Any]] = field(default_factory=list)
    opaque_state: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""


@dataclass(slots=True)
class RunCheckpoint:
    """Durable handoff state for a paused or budget-continued main run."""

    checkpoint_id: str
    run_id: str
    objective: str
    status: str
    stop_reason: str = ""
    next_action: str = ""
    main_model_calls: int = 0
    auxiliary_model_calls: int = 0
    tool_steps: int = 0
    budget_continuations: int = 0
    active_context_tokens: int = 0
    evidence: list[str] = field(default_factory=list)
    created_at: str = ""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class SessionStore:
    """Session-scoped transcript, task snapshot, and artifact storage."""

    def __init__(self, cwd: Path, session_id: str | None = None, *, session_dir: Path | None = None) -> None:
        self.cwd = cwd.resolve()
        self.root = self.cwd / DEFAULT_SESSION_DIR
        self.root.mkdir(parents=True, exist_ok=True)
        if session_dir is None:
            self.session_id = session_id or datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:8]
            self.session_dir = self.root / self.session_id
        else:
            self.session_dir = session_dir
            self.session_id = session_id or self.session_dir.name
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.transcript_path = self.session_dir / TRANSCRIPT_FILE
        self.path = self.transcript_path
        self.session_path = self.session_dir / SESSION_FILE
        self.tasks_path = self.session_dir / TASKS_FILE
        self.agents_path = self.session_dir / AGENTS_FILE
        self.plans_dir = self.session_dir / PLANS_DIR
        self.plans_path = self.plans_dir / PLANS_FILE
        self.agents_dir = self.session_dir / AGENTS_DIR
        self.tool_results_dir = self.session_dir / TOOL_RESULTS_DIR
        self.plans_dir.mkdir(parents=True, exist_ok=True)
        self.agents_dir.mkdir(parents=True, exist_ok=True)
        self.tool_results_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_root = self.session_dir / CHECKPOINT_DIR
        self.checkpoint_root.mkdir(parents=True, exist_ok=True)
        self.transaction_root = self.session_dir / APPLY_TRANSACTION_DIR
        self.transaction_root.mkdir(parents=True, exist_ok=True)
        if session_dir is None and session_id and not self.path.exists():
            raise FileNotFoundError(f"Session not found: {session_id}")
        if (session_id is None and session_dir is None) or (session_dir is not None and not self.session_path.exists() and not self.path.exists()):
            self._write_session_manifest()

    @property
    def schema_version(self) -> int:
        if not self.session_path.exists():
            return 0
        try:
            data = json.loads(self.session_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return 0
        return int(data.get("schema_version") or 0)

    @property
    def is_legacy(self) -> bool:
        return self.schema_version != SESSION_SCHEMA_VERSION or self._has_legacy_join_group()

    def _has_legacy_join_group(self) -> bool:
        """Fan-in sessions cannot resume after the independent-worker redesign."""

        return self._agents_snapshot_has_join_group(self.agents_path)

    @staticmethod
    def _agents_snapshot_has_join_group(path: Path) -> bool:
        if not path.exists():
            return False
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        agents = data.get("agents") if isinstance(data, dict) else None
        if not isinstance(agents, dict):
            return False
        return any(
            isinstance(payload, dict)
            and bool(payload.get("join_group_id") or payload.get("joinGroupId"))
            for payload in agents.values()
        )

    def _write_session_manifest(self) -> None:
        if self.session_path.exists():
            return
        self.session_path.write_text(
            json.dumps(
                {
                    "schema_version": SESSION_SCHEMA_VERSION,
                    "session_id": self.session_id,
                    "created_at": now_iso(),
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    @classmethod
    def list_sessions(cls, cwd: Path) -> list[str]:
        root = cwd.resolve() / DEFAULT_SESSION_DIR
        if not root.exists():
            return []
        return sorted(path.name for path in root.iterdir() if path.is_dir() and (path / TRANSCRIPT_FILE).exists())

    @classmethod
    def list_session_summaries(cls, cwd: Path) -> list[SessionSummary]:
        root = cwd.resolve() / DEFAULT_SESSION_DIR
        if not root.exists():
            return []
        summaries: list[SessionSummary] = []
        for path in sorted(root.iterdir()):
            transcript = path / TRANSCRIPT_FILE
            if path.is_dir() and transcript.exists():
                summaries.append(cls._summarize_session_file(transcript, session_id=path.name))
        return sorted(summaries, key=lambda item: item.updated_at or item.created_at, reverse=True)

    @classmethod
    def _summarize_session_file(cls, path: Path, *, session_id: str = "") -> SessionSummary:
        title = ""
        fallback = ""
        created_at = ""
        updated_at = ""
        event_count = 0
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            lines = []
        for line in lines:
            if not line.strip():
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            event_count += 1
            timestamp = str(data.get("created_at") or "")
            created_at = created_at or timestamp
            updated_at = timestamp or updated_at
            payload = dict(data.get("payload") or {})
            event_type = str(data.get("type") or "")
            if event_type == "session_meta" and payload.get("title") is not None:
                title = str(payload.get("title") or "").strip()
            elif event_type == "message" and payload.get("role") == "user":
                content = str(payload.get("content") or "").strip()
                if content:
                    fallback = content
        fallback = _one_line(fallback)
        display_title = title or fallback or path.stem
        manifest = path.parent / SESSION_FILE
        schema_version = 0
        if manifest.exists():
            try:
                schema_version = int(json.loads(manifest.read_text(encoding="utf-8")).get("schema_version") or 0)
            except (OSError, ValueError, TypeError):
                schema_version = 0
        is_legacy = schema_version != SESSION_SCHEMA_VERSION or cls._agents_snapshot_has_join_group(path.parent / AGENTS_FILE)
        return SessionSummary(
            session_id=session_id or path.parent.name,
            title=_one_line(display_title),
            created_at=created_at,
            updated_at=updated_at or created_at,
            event_count=event_count,
            fallback_summary=fallback,
            schema_version=schema_version,
            is_legacy=is_legacy,
        )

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

    def append_run_checkpoint(self, payload: dict[str, Any]) -> SessionEvent:
        data = dict(payload)
        data.setdefault("checkpoint_id", f"run-cp-{uuid4().hex[:12]}")
        data.setdefault("run_id", "")
        data.setdefault("objective", "")
        data.setdefault("status", "paused")
        data.setdefault("stop_reason", "")
        data.setdefault("next_action", "")
        data.setdefault("main_model_calls", 0)
        data.setdefault("auxiliary_model_calls", 0)
        data.setdefault("tool_steps", 0)
        data.setdefault("budget_continuations", 0)
        data.setdefault("active_context_tokens", 0)
        data.setdefault("evidence", [])
        return self.append("run_checkpoint", data)

    def latest_run_checkpoint(self) -> RunCheckpoint | None:
        for event in reversed(self.load()):
            if event.type != "run_checkpoint":
                continue
            payload = dict(event.payload)
            return RunCheckpoint(
                checkpoint_id=str(payload.get("checkpoint_id") or ""),
                run_id=str(payload.get("run_id") or ""),
                objective=str(payload.get("objective") or ""),
                status=str(payload.get("status") or "paused"),
                stop_reason=str(payload.get("stop_reason") or ""),
                next_action=str(payload.get("next_action") or ""),
                main_model_calls=int(payload.get("main_model_calls") or 0),
                auxiliary_model_calls=int(payload.get("auxiliary_model_calls") or 0),
                tool_steps=int(payload.get("tool_steps") or 0),
                budget_continuations=int(payload.get("budget_continuations") or 0),
                active_context_tokens=int(payload.get("active_context_tokens") or 0),
                evidence=[str(item) for item in payload.get("evidence") or []],
                created_at=event.created_at,
            )
        return None

    def append_message(self, payload: dict[str, Any]) -> SessionEvent:
        return self.append("message", self._normalize_message(payload))

    def append_steer_event(self, payload: dict[str, Any]) -> SessionEvent:
        data = dict(payload)
        data.setdefault("steer_id", f"steer-{uuid4().hex[:12]}")
        data.setdefault("status", "queued")
        return self.append("steer_event", data)

    def pending_steers(self) -> list[dict[str, Any]]:
        pending: dict[str, dict[str, Any]] = {}
        order: list[str] = []
        for event in self.load():
            if event.type != "steer_event":
                continue
            steer_id = str(event.payload.get("steer_id") or "")
            if not steer_id:
                continue
            status = str(event.payload.get("status") or "queued")
            if status == "queued":
                if steer_id not in pending:
                    order.append(steer_id)
                pending[steer_id] = dict(event.payload)
            else:
                pending.pop(steer_id, None)
        return [pending[steer_id] for steer_id in order if steer_id in pending]

    def append_session_meta(self, payload: dict[str, Any]) -> SessionEvent:
        data = dict(payload)
        data.setdefault("updated_at", now_iso())
        return self.append("session_meta", data)

    def set_title(self, title: str) -> SessionEvent:
        return self.append_session_meta({"title": title.strip()})

    def title(self) -> str:
        for event in reversed(self.load()):
            if event.type == "session_meta" and event.payload.get("title") is not None:
                return str(event.payload.get("title") or "").strip()
        return ""

    def append_compaction(self, payload: dict[str, Any]) -> SessionEvent:
        data = dict(payload)
        data.setdefault("compaction_id", f"cmp-{uuid4().hex[:12]}")
        data.setdefault("strategy", "local")
        data.setdefault("focus", "")
        data.setdefault("summary", "")
        data.setdefault("summary_markdown", data.get("summary", ""))
        data.setdefault("recent_tail", "")
        data.setdefault("trigger_reason", "")
        data.setdefault("phase", "")
        data.setdefault("source_message_ids", [])
        data.setdefault("retained_message_ids", [])
        data.setdefault("cleared_tool_results", [])
        data.setdefault("before_chars", 0)
        data.setdefault("after_chars", 0)
        data.setdefault("before_tokens", 0)
        data.setdefault("after_tokens", 0)
        data.setdefault("active_tokens_before", data.get("before_tokens", 0))
        data.setdefault("active_tokens_after", data.get("after_tokens", 0))
        data.setdefault("model_context_window_tokens", 0)
        data.setdefault("target_tokens", 0)
        data.setdefault("compaction_usage", {})
        data.setdefault("quality_warnings", [])
        data.setdefault("provider_items", [])
        data.setdefault("opaque_state", {})
        return self.append("compaction", data)

    def append_task_event(self, payload: dict[str, Any]) -> SessionEvent:
        data = dict(payload)
        data.setdefault("task_event_id", f"task-evt-{uuid4().hex[:12]}")
        data.setdefault("created_at", now_iso())
        event = self.append("task_event", data)
        data = self._merge_task_payload_defaults(data)
        task = self._task_from_payload(data, created_at=event.created_at)
        if task.id:
            self._upsert_task_snapshot(task)
        return event

    def append_plan_event(self, payload: dict[str, Any]) -> SessionEvent:
        data = dict(payload)
        data.setdefault("schema_version", PLAN_SNAPSHOT_SCHEMA_VERSION)
        data.setdefault("plan_event_id", f"plan-evt-{uuid4().hex[:12]}")
        data.setdefault("created_at", now_iso())
        data.setdefault("updated_at", data["created_at"])
        plan = self._plan_from_payload(data, created_at=data["created_at"])
        if plan.plan_id:
            plan = self._prepare_plan_artifact(plan)
            data.update(plan.to_dict())
        event = self.append("plan_event", data)
        if plan.plan_id:
            self._upsert_plan_snapshot(plan)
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

    def messages(self) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        for index, event in enumerate(self.load()):
            if event.type == "message":
                messages.append(self._normalize_message(event.payload, fallback_index=index))
        return messages

    def active_messages_after_compaction(self) -> list[dict[str, Any]]:
        events = self.load()
        last_compaction_index = next((index for index in range(len(events) - 1, -1, -1) if events[index].type == "compaction"), None)
        if last_compaction_index is None:
            return [
                self._normalize_message(event.payload, fallback_index=index)
                for index, event in enumerate(events)
                if event.type == "message"
            ]

        compaction = self._compaction_from_payload({**events[last_compaction_index].payload, "created_at": events[last_compaction_index].created_at})
        retained = set(compaction.retained_message_ids)
        source = set(compaction.source_message_ids)
        active: list[dict[str, Any]] = []
        for index, event in enumerate(events):
            if event.type != "message":
                continue
            message = self._normalize_message(event.payload, fallback_index=index)
            message_id = str(message.get("id", ""))
            if index > last_compaction_index:
                active.append(message)
            elif retained and message_id in retained:
                active.append(message)
            elif not retained and message_id not in source:
                active.append(message)
        return active

    def load_runtime_events(self) -> list[AgentEvent]:
        events: list[AgentEvent] = []
        for item in self.load():
            if item.type != "runtime_event":
                continue
            payload = dict(item.payload)
            run_id = str(payload.pop("run_id", ""))
            name = str(payload.pop("event", ""))
            if not name or not run_id:
                continue
            events.append(AgentEvent(event=name, run_id=run_id, payload=payload))
        return events

    def latest_context_summary(self) -> str:
        compaction = self.latest_compaction()
        if compaction is not None:
            return compaction.summary
        for event in reversed(self.load()):
            if event.type == "context_summary":
                return str(event.payload.get("summary", ""))
        return ""

    def latest_compaction(self) -> CompactionRecord | None:
        for event in reversed(self.load()):
            if event.type == "compaction":
                payload = dict(event.payload)
                payload.setdefault("created_at", event.created_at)
                return self._compaction_from_payload(payload)
            if event.type == "context_summary":
                summary = str(event.payload.get("summary", ""))
                if summary:
                    return CompactionRecord(
                        compaction_id=str(event.payload.get("compaction_id", "legacy-context-summary")),
                        strategy="legacy",
                        focus=str(event.payload.get("focus", "")),
                        summary=summary,
                        summary_markdown=summary,
                        created_at=event.created_at,
                    )
        return None

    def list_compactions(self) -> list[CompactionRecord]:
        records: list[CompactionRecord] = []
        for event in self.load():
            if event.type != "compaction":
                continue
            records.append(self._compaction_from_payload({**event.payload, "created_at": event.created_at}))
        return records

    def get_compaction(self, compaction_id: str) -> CompactionRecord | None:
        return next((item for item in self.list_compactions() if item.compaction_id == compaction_id), None)

    def latest_tasks(self) -> list[TaskItem]:
        snapshot = self._load_task_snapshot()
        if snapshot is not None:
            return snapshot
        return self._rebuild_task_snapshot_from_transcript(write=True)

    def _rebuild_task_snapshot_from_transcript(self, *, write: bool) -> list[TaskItem]:
        tasks: dict[str, TaskItem] = {}
        order: list[str] = []
        for event in self.load():
            if event.type != "task_event":
                continue
            task = self._task_from_payload(event.payload, created_at=event.created_at)
            if not task.id:
                continue
            if task.id not in tasks:
                order.append(task.id)
            tasks[task.id] = task
        self._refresh_task_list_statuses(tasks)
        rebuilt = [tasks[task_id] for task_id in order if task_id in tasks]
        if write:
            self._write_task_snapshot(rebuilt)
        return rebuilt

    def get_task(self, task_id: str) -> TaskItem | None:
        for task in self.latest_tasks():
            if task.id == task_id:
                return task
        return None

    def latest_agents(self) -> list[AgentRunRecord]:
        snapshot = self._load_agent_snapshot()
        return snapshot or []

    def get_agent(self, agent_id: str) -> AgentRunRecord | None:
        for record in self.latest_agents():
            if record.agent_id == agent_id:
                return record
        return None

    def upsert_agent_record(self, record: AgentRunRecord | dict[str, Any]) -> AgentRunRecord:
        prepared = record if isinstance(record, AgentRunRecord) else AgentRunRecord.from_payload(record)
        if not prepared.agent_id:
            raise ValueError("agent_id is required")
        existing = self.get_agent(prepared.agent_id)
        now = now_iso()
        if existing is not None:
            data = existing.to_dict()
            data.update({key: value for key, value in prepared.to_dict().items() if _has_agent_value(value)})
            data["updated_at"] = prepared.updated_at or now
            if str(data.get("status") or "") in {AgentWorkerStatus.QUEUED.value, AgentWorkerStatus.RUNNING.value, AgentWorkerStatus.WAITING_PERMISSION.value, AgentWorkerStatus.IDLE.value}:
                data["completed_at"] = ""
            prepared = AgentRunRecord.from_payload(data)
        else:
            if not prepared.started_at:
                prepared.started_at = now
            if not prepared.updated_at:
                prepared.updated_at = prepared.started_at
        if prepared.status in {AgentWorkerStatus.COMPLETED, AgentWorkerStatus.BLOCKED, AgentWorkerStatus.FAILED, AgentWorkerStatus.CANCELLED, AgentWorkerStatus.PAUSED} and not prepared.completed_at:
            prepared.completed_at = now
        self._upsert_agent_snapshot(prepared)
        self.append(
            "agent_event",
            {
                "agent_event_id": f"agent-evt-{uuid4().hex[:12]}",
                "created_at": now,
                **prepared.to_dict(),
            },
        )
        return prepared

    def update_agent_record(self, agent_id: str, **updates: Any) -> AgentRunRecord | None:
        existing = self.get_agent(agent_id)
        if existing is None:
            return None
        data = existing.to_dict()
        data.update(updates)
        data["updated_at"] = str(updates.get("updated_at") or now_iso())
        return self.upsert_agent_record(AgentRunRecord.from_payload(data))

    def mark_active_agents_paused(self) -> list[AgentRunRecord]:
        paused: list[AgentRunRecord] = []
        for record in self.latest_agents():
            if record.status not in {AgentWorkerStatus.QUEUED, AgentWorkerStatus.RUNNING, AgentWorkerStatus.WAITING_PERMISSION, AgentWorkerStatus.IDLE}:
                continue
            updated = self.update_agent_record(
                record.agent_id,
                status=AgentWorkerStatus.PAUSED.value,
                last_event="paused because AgentLab exited before this background subagent finished",
                waiting_for="",
            )
            if updated is not None:
                paused.append(updated)
        return paused

    def latest_plans(self) -> list[PlanArtifact]:
        self.sync_plan_files()
        snapshot = self._load_plan_snapshot()
        if snapshot is not None:
            return snapshot
        return self._rebuild_plan_snapshot_from_transcript(write=True)

    def _rebuild_plan_snapshot_from_transcript(self, *, write: bool) -> list[PlanArtifact]:
        plans: dict[str, PlanArtifact] = {}
        order: list[str] = []
        for event in self.load():
            if event.type != "plan_event":
                continue
            plan = self._plan_from_payload(event.payload, created_at=event.created_at)
            if not plan.plan_id:
                continue
            if plan.plan_id not in plans:
                order.append(plan.plan_id)
            plans[plan.plan_id] = plan
        rebuilt = [self._prepare_plan_artifact(plans[plan_id]) for plan_id in order if plan_id in plans]
        if write:
            self._write_plan_snapshot(rebuilt)
        return rebuilt

    def latest_plan(self) -> PlanArtifact | None:
        plans = self.latest_plans()
        return plans[-1] if plans else None

    def latest_approved_plan(self) -> PlanArtifact | None:
        for plan in reversed(self.latest_plans()):
            if plan.status == PlanStatus.APPROVED:
                return plan
        return None

    def get_plan(self, plan_id: str) -> PlanArtifact | None:
        for plan in self.latest_plans():
            if plan.plan_id == plan_id:
                return plan
        return None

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

    def record_apply_transaction(self, label: str, files: list[ApplyTransactionFile]) -> str:
        transaction_id = f"tx-{uuid4().hex[:12]}"
        record = ApplyTransactionRecord(
            transaction_id=transaction_id,
            label=label,
            files=files,
            created_at=now_iso(),
        )
        self._write_apply_transaction(record)
        self.append(
            "apply_transaction",
            {
                "transaction_id": transaction_id,
                "label": label,
                "files": [file.path for file in record.files],
            },
        )
        return transaction_id

    def list_apply_transactions(self) -> list[ApplyTransactionRecord]:
        records: list[ApplyTransactionRecord] = []
        for file in sorted(self.transaction_root.glob("*.json")):
            data = json.loads(file.read_text(encoding="utf-8"))
            records.append(
                ApplyTransactionRecord(
                    transaction_id=data["transaction_id"],
                    label=data["label"],
                    files=[ApplyTransactionFile(**item) for item in data["files"]],
                    created_at=data["created_at"],
                )
            )
        return records

    def latest_apply_transaction(self) -> ApplyTransactionRecord | None:
        records = self.list_apply_transactions()
        return records[-1] if records else None

    def get_apply_transaction(self, transaction_id: str) -> ApplyTransactionRecord | None:
        try:
            return self._load_apply_transaction(transaction_id)
        except FileNotFoundError:
            return None

    def undo_apply_transaction(self, transaction_id: str) -> ApplyTransactionRecord:
        record = self._load_apply_transaction(transaction_id)
        for file in record.files:
            path = self.cwd / file.path
            if file.after_exists:
                if not path.exists() or not path.is_file():
                    raise RuntimeError(f"Cannot undo {transaction_id}: current file missing: {file.path}")
                current = path.read_text(encoding="utf-8", errors="replace")
                if _hash_text(current) != file.after_hash:
                    raise RuntimeError(f"Cannot undo {transaction_id}: file changed after apply: {file.path}")
            elif path.exists():
                raise RuntimeError(f"Cannot undo {transaction_id}: deleted file was recreated: {file.path}")
        for file in record.files:
            path = self.cwd / file.path
            if file.before_exists:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(file.before_content, encoding="utf-8")
            elif path.exists():
                path.unlink()
        self.append("undo", {"transaction_id": transaction_id, "label": record.label, "files": [file.path for file in record.files]})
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

    def _write_apply_transaction(self, record: ApplyTransactionRecord) -> None:
        path = self.transaction_root / f"{record.transaction_id}.json"
        path.write_text(json.dumps(asdict(record), ensure_ascii=False, indent=2), encoding="utf-8")

    def _load_apply_transaction(self, transaction_id: str) -> ApplyTransactionRecord:
        path = self.transaction_root / f"{transaction_id}.json"
        if not path.exists():
            raise FileNotFoundError(f"Apply transaction not found: {transaction_id}")
        data = json.loads(path.read_text(encoding="utf-8"))
        return ApplyTransactionRecord(
            transaction_id=data["transaction_id"],
            label=data["label"],
            files=[ApplyTransactionFile(**item) for item in data["files"]],
                created_at=data["created_at"],
        )

    def agent_store(self, agent_id: str) -> "SessionStore":
        safe_id = _safe_artifact_name(agent_id or f"agent-{uuid4().hex[:10]}")
        return SessionStore(self.cwd, safe_id, session_dir=self.agents_dir / safe_id)

    def subagent_store(self, sub_run_id: str) -> "SessionStore":
        return self.agent_store(sub_run_id)

    def _rewrite_events(self, events: list[SessionEvent]) -> None:
        with self.path.open("w", encoding="utf-8") as file:
            for event in events:
                file.write(json.dumps(asdict(event), ensure_ascii=False) + "\n")

    def _load_task_snapshot(self) -> list[TaskItem] | None:
        if not self.tasks_path.exists():
            return None
        try:
            data = json.loads(self.tasks_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if int(data.get("schema_version") or 0) != TASK_SNAPSHOT_SCHEMA_VERSION:
            return None
        raw_tasks = dict(data.get("tasks") or {})
        order = [str(item) for item in data.get("order", [])]
        tasks: dict[str, TaskItem] = {}
        for task_id, payload in raw_tasks.items():
            if not isinstance(payload, dict):
                continue
            task = self._task_from_payload(payload)
            if task.id:
                tasks[task.id or str(task_id)] = task
        self._refresh_task_list_statuses(tasks)
        return [tasks[task_id] for task_id in order if task_id in tasks]

    def _merge_task_payload_defaults(self, payload: dict[str, Any]) -> dict[str, Any]:
        task_id = str(payload.get("id") or payload.get("task_id") or "")
        if not task_id:
            return payload
        snapshot = self._load_task_snapshot()
        existing = next((task for task in snapshot or [] if task.id == task_id), None)
        if existing is None:
            return payload
        merged = dict(payload)
        defaults = {
            "execution_hint": existing.execution_hint.value,
            "workspace_scope": list(existing.workspace_scope),
            "parallel_group": existing.parallel_group,
        }
        for key, value in defaults.items():
            camel_key = "".join([key.split("_")[0], *[part.capitalize() for part in key.split("_")[1:]]])
            if key not in merged and camel_key not in merged:
                merged[key] = value
        return merged

    def _upsert_task_snapshot(self, task: TaskItem) -> None:
        existing = self._load_task_snapshot()
        tasks = {item.id: item for item in existing or [] if item.id}
        order = [item.id for item in existing or [] if item.id]
        if task.id not in tasks:
            order.append(task.id)
        tasks[task.id] = task
        self._refresh_task_list_statuses(tasks)
        self._write_task_snapshot([tasks[task_id] for task_id in order if task_id in tasks])

    def _write_task_snapshot(self, tasks: list[TaskItem]) -> None:
        task_map = {task.id: task for task in tasks if task.id}
        self._refresh_task_list_statuses(task_map)
        order = [task.id for task in tasks if task.id in task_map]
        payload = {
            "schema_version": TASK_SNAPSHOT_SCHEMA_VERSION,
            "session_id": self.session_id,
            "updated_at": now_iso(),
            "order": order,
            "tasks": {task_id: task_map[task_id].to_dict() for task_id in order},
        }
        tmp_path = self.tasks_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_path.replace(self.tasks_path)

    def _load_agent_snapshot(self) -> list[AgentRunRecord] | None:
        if not self.agents_path.exists():
            return None
        try:
            data = json.loads(self.agents_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if int(data.get("schema_version") or 0) != AGENT_SNAPSHOT_SCHEMA_VERSION:
            return None
        raw = dict(data.get("agents") or {})
        order = [str(item) for item in data.get("order", [])]
        records: dict[str, AgentRunRecord] = {}
        for agent_id, payload in raw.items():
            if not isinstance(payload, dict):
                continue
            record = AgentRunRecord.from_payload(payload)
            if record.agent_id:
                records[record.agent_id or str(agent_id)] = record
        return [records[agent_id] for agent_id in order if agent_id in records]

    def _upsert_agent_snapshot(self, record: AgentRunRecord) -> None:
        existing = self._load_agent_snapshot()
        records = {item.agent_id: item for item in existing or [] if item.agent_id}
        order = [item.agent_id for item in existing or [] if item.agent_id]
        if record.agent_id not in records:
            order.append(record.agent_id)
        records[record.agent_id] = record
        self._write_agent_snapshot([records[agent_id] for agent_id in order if agent_id in records])

    def _write_agent_snapshot(self, records: list[AgentRunRecord]) -> None:
        record_map = {record.agent_id: record for record in records if record.agent_id}
        order = [record.agent_id for record in records if record.agent_id in record_map]
        payload = {
            "schema_version": AGENT_SNAPSHOT_SCHEMA_VERSION,
            "session_id": self.session_id,
            "updated_at": now_iso(),
            "order": order,
            "agents": {agent_id: record_map[agent_id].to_dict() for agent_id in order},
        }
        tmp_path = self.agents_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_path.replace(self.agents_path)

    def sync_plan_files(self) -> list[PlanArtifact]:
        snapshot = self._load_plan_snapshot()
        if snapshot is None:
            snapshot = self._rebuild_plan_snapshot_from_transcript(write=True)
        synced: list[PlanArtifact] = []
        for plan in snapshot:
            if plan.status not in ACTIVE_PLAN_STATUSES:
                synced.append(plan)
                continue
            path = self._plan_markdown_path(plan)
            if not path.exists():
                synced.append(plan)
                continue
            try:
                markdown = path.read_text(encoding="utf-8")
            except OSError:
                synced.append(plan)
                continue
            digest = _hash_text(markdown)
            if digest == plan.file_hash:
                synced.append(plan)
                continue
            updated = PlanArtifact(
                plan_id=plan.plan_id,
                run_id=plan.run_id,
                prompt=plan.prompt,
                title=plan.title,
                markdown=markdown,
                schema_version=plan.schema_version,
                status=plan.status,
                decision=plan.decision,
                feedback=plan.feedback,
                file_path=plan.file_path,
                file_hash=digest,
                source="user_edit",
                supersedes=list(plan.supersedes),
                created_at=plan.created_at,
                updated_at=now_iso(),
                completed_at=plan.completed_at,
            )
            self.append_plan_event(updated.to_dict())
            synced.append(updated)
        return synced

    def _load_plan_snapshot(self) -> list[PlanArtifact] | None:
        if not self.plans_path.exists():
            return None
        try:
            data = json.loads(self.plans_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if int(data.get("schema_version") or 0) != PLAN_SNAPSHOT_SCHEMA_VERSION:
            return None
        raw_plans = dict(data.get("plans") or {})
        order = [str(item) for item in data.get("order", [])]
        plans: dict[str, PlanArtifact] = {}
        for plan_id, payload in raw_plans.items():
            if not isinstance(payload, dict):
                continue
            plan = self._plan_from_payload(payload)
            if plan.plan_id:
                plans[plan.plan_id or str(plan_id)] = plan
        return [plans[plan_id] for plan_id in order if plan_id in plans]

    def _upsert_plan_snapshot(self, plan: PlanArtifact) -> None:
        existing = self._load_plan_snapshot()
        plans = {item.plan_id: item for item in existing or [] if item.plan_id}
        order = [item.plan_id for item in existing or [] if item.plan_id]
        if plan.plan_id not in plans:
            order.append(plan.plan_id)
        plans[plan.plan_id] = plan
        self._write_plan_snapshot([plans[plan_id] for plan_id in order if plan_id in plans])

    def _write_plan_snapshot(self, plans: list[PlanArtifact]) -> None:
        plan_map = {plan.plan_id: plan for plan in plans if plan.plan_id}
        order = [plan.plan_id for plan in plans if plan.plan_id in plan_map]
        active = next((plan.plan_id for plan in reversed(plans) if plan.status == PlanStatus.APPROVED), "")
        payload = {
            "schema_version": PLAN_SNAPSHOT_SCHEMA_VERSION,
            "session_id": self.session_id,
            "updated_at": now_iso(),
            "active_plan_id": active,
            "order": order,
            "plans": {plan_id: plan_map[plan_id].to_dict() for plan_id in order},
        }
        tmp_path = self.plans_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_path.replace(self.plans_path)

    def _prepare_plan_artifact(self, plan: PlanArtifact) -> PlanArtifact:
        file_path = plan.file_path or f"{PLANS_DIR}/{_safe_artifact_name(plan.plan_id)}.md"
        prepared = PlanArtifact(
            plan_id=plan.plan_id,
            run_id=plan.run_id,
            prompt=plan.prompt,
            title=plan.title,
            markdown=plan.markdown,
            schema_version=plan.schema_version or PLAN_SNAPSHOT_SCHEMA_VERSION,
            status=plan.status,
            decision=plan.decision,
            feedback=plan.feedback,
            file_path=file_path,
            file_hash=plan.file_hash or _hash_text(plan.markdown),
            source=plan.source or "model",
            supersedes=list(plan.supersedes),
            created_at=plan.created_at,
            updated_at=plan.updated_at,
            completed_at=plan.completed_at,
        )
        path = self._plan_markdown_path(prepared)
        if prepared.status in ACTIVE_PLAN_STATUSES and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(prepared.markdown, encoding="utf-8")
        if prepared.status in ACTIVE_PLAN_STATUSES:
            try:
                existing = path.read_text(encoding="utf-8")
            except OSError:
                existing = prepared.markdown
            if existing != prepared.markdown and prepared.source != "user_edit":
                path.write_text(prepared.markdown, encoding="utf-8")
            prepared.file_hash = _hash_text(prepared.markdown)
        return prepared

    def _plan_markdown_path(self, plan: PlanArtifact) -> Path:
        raw = plan.file_path or f"{PLANS_DIR}/{_safe_artifact_name(plan.plan_id)}.md"
        candidate = (self.session_dir / raw).resolve()
        plans_root = self.plans_dir.resolve()
        try:
            candidate.relative_to(plans_root)
        except ValueError:
            candidate = plans_root / f"{_safe_artifact_name(plan.plan_id)}.md"
        return candidate

    def _should_spill_tool_result(self, message: dict[str, Any], content: str, metadata: dict[str, Any]) -> bool:
        if message.get("role") != "tool":
            return False
        if metadata.get("tool_result_spilled"):
            return False
        return len(content) > TOOL_RESULT_SPILL_CHAR_LIMIT

    def _spill_tool_result(self, message: dict[str, Any], content: str, metadata: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        tool_call_id = str(message.get("tool_call_id") or metadata.get("tool_call_id") or message.get("id") or uuid4().hex)
        filename = _safe_artifact_name(tool_call_id) + ".txt"
        path = self.tool_results_dir / filename
        path.write_text(content, encoding="utf-8")
        digest = _hash_text(content)
        relative_path = f"{TOOL_RESULTS_DIR}/{filename}"
        line_count = content.count("\n") + (1 if content else 0)
        updated = dict(metadata)
        updated.update(
            {
                "tool_result_spilled": True,
                "tool_result_path": relative_path,
                "artifact_ref": relative_path,
                "full_char_count": len(content),
                "full_sha256": digest,
                "full_lines": line_count,
                "truncated_for_model": True,
            }
        )
        status_line, _, _ = content.partition("\n")
        summary = {
            "path": relative_path,
            "chars": len(content),
            "lines": line_count,
            "sha256": digest[:16],
            "read_with": "read_artifact",
            "legacy_read_with": "read_tool_result",
        }
        replacement = "\n".join(
            part
            for part in (
                status_line.strip(),
                "tool_result_spilled=" + json.dumps(summary, ensure_ascii=False),
            )
            if part
        )
        return replacement, updated

    def write_tool_result_artifact(self, *, tool_call_id: str, tool_name: str, content: str, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        """Persist full tool output while a tool returns a model-sized preview."""

        message = {
            "role": "tool",
            "tool_call_id": tool_call_id or uuid4().hex,
            "name": tool_name,
        }
        _, updated = self._spill_tool_result(message, content, dict(metadata or {}))
        return updated

    def _normalize_message(self, payload: dict[str, Any], fallback_index: int | None = None) -> dict[str, Any]:
        message = dict(payload)
        message.setdefault("id", f"msg-{fallback_index}" if fallback_index is not None else f"msg-{uuid4().hex[:12]}")
        message.setdefault("created_at", now_iso())
        content = str(message.get("content", ""))
        metadata = dict(message.get("metadata") or {})
        if message.get("role") == "tool":
            metadata.setdefault("tool_name", message.get("name", ""))
            metadata.setdefault("tool_call_id", message.get("tool_call_id", ""))
            if self._should_spill_tool_result(message, content, metadata):
                content, metadata = self._spill_tool_result(message, content, metadata)
                message["content"] = content
        message.setdefault("char_count", len(content))
        message.setdefault("estimated_tokens", estimate_tokens(content))
        message["metadata"] = metadata
        return message

    def _compaction_from_payload(self, payload: dict[str, Any]) -> CompactionRecord:
        return CompactionRecord(
            compaction_id=str(payload.get("compaction_id", "")),
            strategy=str(payload.get("strategy", "local")),
            focus=str(payload.get("focus", "")),
            summary=str(payload.get("summary", "")),
            summary_markdown=str(payload.get("summary_markdown") or payload.get("summary", "")),
            recent_tail=str(payload.get("recent_tail", "")),
            trigger_reason=str(payload.get("trigger_reason", "")),
            phase=str(payload.get("phase", "")),
            source_message_ids=[str(item) for item in payload.get("source_message_ids", [])],
            retained_message_ids=[str(item) for item in payload.get("retained_message_ids", [])],
            cleared_tool_results=[str(item) for item in payload.get("cleared_tool_results", [])],
            before_chars=int(payload.get("before_chars", 0) or 0),
            after_chars=int(payload.get("after_chars", 0) or 0),
            before_tokens=int(payload.get("before_tokens", 0) or 0),
            after_tokens=int(payload.get("after_tokens", 0) or 0),
            active_tokens_before=int(payload.get("active_tokens_before", payload.get("before_tokens", 0)) or 0),
            active_tokens_after=int(payload.get("active_tokens_after", payload.get("after_tokens", 0)) or 0),
            model_context_window_tokens=int(payload.get("model_context_window_tokens", 0) or 0),
            target_tokens=int(payload.get("target_tokens", 0) or 0),
            compaction_usage=dict(payload.get("compaction_usage", {}) or {}),
            quality_warnings=[str(item) for item in payload.get("quality_warnings", [])],
            provider_items=list(payload.get("provider_items", []) or []),
            opaque_state=dict(payload.get("opaque_state", {}) or {}),
            created_at=str(payload.get("created_at", "")),
        )

    def _task_from_payload(self, payload: dict[str, Any], *, created_at: str = "") -> TaskItem:
        schema_version = int(payload.get("schema_version") or payload.get("schemaVersion") or 0)
        if schema_version != 2:
            return TaskItem(id="", subject="")
        status_value = str(payload.get("status", TaskStatus.PENDING.value))
        try:
            status = TaskStatus(status_value)
        except ValueError:
            status = TaskStatus.PENDING
        execution_hint_value = str(payload.get("execution_hint") or payload.get("executionHint") or TaskExecutionHint.AUTO.value)
        try:
            execution_hint = TaskExecutionHint(execution_hint_value)
        except ValueError:
            execution_hint = TaskExecutionHint.AUTO
        timestamp = str(payload.get("updated_at") or payload.get("created_at") or created_at)
        return TaskItem(
            id=str(payload.get("id") or payload.get("task_id") or ""),
            subject=str(payload.get("subject", "")),
            schema_version=schema_version,
            description=str(payload.get("description", "")),
            status=status,
            active_form=str(payload.get("active_form") or payload.get("activeForm") or ""),
            owner=str(payload.get("owner") or "main"),
            parent_id=str(payload.get("parent_id") or payload.get("parentId") or ""),
            depends_on=[str(item) for item in payload.get("depends_on", payload.get("dependsOn", [])) or []],
            blocks=[str(item) for item in payload.get("blocks", []) or []],
            execution_hint=execution_hint,
            workspace_scope=[str(item) for item in payload.get("workspace_scope", payload.get("workspaceScope", [])) or []],
            parallel_group=str(payload.get("parallel_group") or payload.get("parallelGroup") or ""),
            plan_id=str(payload.get("plan_id") or payload.get("planId") or ""),
            run_id=str(payload.get("run_id") or payload.get("runId") or ""),
            acceptance_criteria=[str(item) for item in payload.get("acceptance_criteria", payload.get("acceptanceCriteria", [])) or []],
            verify_commands=[str(item) for item in payload.get("verify_commands", payload.get("verifyCommands", [])) or []],
            evidence=[
                TaskEvidence.from_payload(dict(item))
                for item in payload.get("evidence", []) or []
                if isinstance(item, dict)
            ],
            blocker_reason=str(payload.get("blocker_reason") or payload.get("blockerReason") or ""),
            blocked_by=[str(item) for item in payload.get("blocked_by", payload.get("blockedBy", [])) or []],
            next_action=str(payload.get("next_action") or payload.get("nextAction") or ""),
            attempts=int(payload.get("attempts") or 0),
            supersedes=[str(item) for item in payload.get("supersedes", []) or []],
            replan_reason=str(payload.get("replan_reason") or payload.get("replanReason") or ""),
            created_at=str(payload.get("created_at") or created_at or timestamp),
            updated_at=timestamp,
            completed_at=str(payload.get("completed_at") or payload.get("completedAt") or ""),
        )

    def _refresh_task_list_statuses(self, tasks: dict[str, TaskItem]) -> None:
        completed = {task_id for task_id, task in tasks.items() if task.status == TaskStatus.COMPLETED}
        for task in tasks.values():
            if task.status != TaskStatus.PENDING:
                continue
            task.blocked_by = [dep for dep in task.depends_on if dep not in completed]

    def _plan_from_payload(self, payload: dict[str, Any], *, created_at: str = "") -> PlanArtifact:
        data = dict(payload)
        timestamp = str(data.get("updated_at") or data.get("created_at") or created_at)
        data.setdefault("created_at", str(data.get("created_at") or created_at or timestamp))
        data.setdefault("updated_at", timestamp)
        if "status" not in data:
            data["status"] = PlanStatus.PROPOSED.value
        if data.get("decision"):
            try:
                PlanDecision(str(data["decision"]))
            except ValueError:
                data["decision"] = ""
        return PlanArtifact.from_payload(data)


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    # A flat chars/4 estimate materially undercounts CJK-heavy sessions.  This
    # remains a provider-neutral fallback, so deliberately prefer headroom.
    cjk = sum(1 for char in text if "\u3400" <= char <= "\u9fff")
    other = len(text) - cjk
    return max(1, cjk + (other + 3) // 4)


def _one_line(text: str, limit: int = 80) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 3].rstrip() + "..."


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _has_agent_value(value: Any) -> bool:
    return value is not None and value != ""


def _has_subagent_value(value: Any) -> bool:
    return _has_agent_value(value)


def _safe_artifact_name(value: str) -> str:
    cleaned = "".join(char if char.isalnum() or char in {"-", "_", "."} else "-" for char in value.strip())
    return cleaned.strip(".-") or uuid4().hex

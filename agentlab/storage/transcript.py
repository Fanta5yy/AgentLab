"""Append-only Transcript v11 implementation with composable compact summaries."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator
from uuid import uuid4

from agentlab import __version__
from agentlab.storage._atomic import LifecycleLock, LockUnavailableError


SCHEMA_VERSION = 11
LEGACY_SCHEMA_VERSIONS = frozenset({4, 5, 6, 7, 8, 9, 10})
ENTRY_TYPES = {
    "session_start",
    "message",
    "context_injection",
    "session_metadata",
    "compact_boundary",
    "microcompact_boundary",
    "plan_state",
    "plan_file_reference",
    "task_reminder",
    "task_created",
    "task_updated",
    "task_claimed",
    "task_deleted",
    "task_scheduler_event",
    "session_budget",
    "run_ledger_checkpoint",
    "provider_attempt_started",
    "provider_attempt_finished",
    "tool_step_started",
    "tool_step_finished",
    "goal_continuation",
    "run_auto_continued",
    "run_paused",
    "run_finished",
    "run_interrupted",
    "goal_set",
    "goal_evaluation",
    "goal_achieved",
    "goal_impossible",
    "goal_cleared",
    "goal_checkin",
    "agent_started",
    "agent_updated",
    "agent_message",
    "agent_finished",
    "team_state",
    "verification",
    "transaction_event",
    "subagent_event",
    "checkpoint_created",
    "checkpoint_updated",
    "rewind_event",
    "shell_job_started",
    "shell_job_progress",
    "shell_job_backgrounded",
    "shell_job_completed",
    "shell_job_stopped",
    "shell_job_interrupted",
    "shell_job_awaiting_input",
    "shell_cwd_changed",
    "shell_domain_decision",
    "shell_sandbox_retry",
    "sandbox_violation",
    "tool_selection",
    # Kept readable for the early model-switch implementation. New writes use
    # session_metadata(kind=model_selection), but existing sessions may contain
    # this record as a direct entry and must remain resumable.
    "model_selection",
    "security_event",
    "fork_event",
    "team_event",
    "worktree_event",
    "agent_output_scan",
    "run_started",
    "run_resumed",
}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class TranscriptIntegrityError(RuntimeError):
    """Raised when a transcript cannot be safely resumed."""


class TranscriptLockedError(RuntimeError):
    """Raised when another AgentLab process owns the session transcript."""


@dataclass(frozen=True, slots=True)
class TranscriptEntry:
    schema_version: int
    session_id: str
    entry_id: str
    parent_id: str | None
    seq: int
    timestamp: str
    type: str
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "session_id": self.session_id,
            "entry_id": self.entry_id,
            "parent_id": self.parent_id,
            "seq": self.seq,
            "timestamp": self.timestamp,
            "type": self.type,
            "payload": self.payload,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "TranscriptEntry":
        version = int(raw.get("schema_version") or 0)
        if version not in {*LEGACY_SCHEMA_VERSIONS, SCHEMA_VERSION}:
            raise TranscriptIntegrityError("Unsupported transcript schema; only v4-v11 are readable")
        payload = raw.get("payload")
        if not isinstance(payload, dict):
            raise TranscriptIntegrityError("Transcript payload must be an object")
        session_id = str(raw.get("session_id") or "")
        entry_id = str(raw.get("entry_id") or "")
        entry_type = str(raw.get("type") or "")
        if not session_id or not entry_id or not entry_type:
            raise TranscriptIntegrityError("Transcript entry is missing required identity fields")
        if entry_type not in ENTRY_TYPES:
            raise TranscriptIntegrityError(f"Unsupported transcript record type: {entry_type}")
        if "seq" not in raw or isinstance(raw["seq"], bool):
            raise TranscriptIntegrityError("Transcript entry is missing a valid seq")
        try:
            seq = int(raw["seq"])
        except (TypeError, ValueError) as exc:
            raise TranscriptIntegrityError("Transcript entry is missing a valid seq") from exc
        if seq < 0:
            raise TranscriptIntegrityError("Transcript seq cannot be negative")
        parent = raw.get("parent_id")
        return cls(
            schema_version=version,
            session_id=session_id,
            entry_id=entry_id,
            parent_id=str(parent) if parent else None,
            seq=seq,
            timestamp=str(raw.get("timestamp") or ""),
            type=entry_type,
            payload=payload,
        )


class TranscriptReader:
    def __init__(self, path: Path, session_id: str | None = None) -> None:
        self.path = path
        self.session_id = session_id

    def _quarantine_tail(self, fragment: bytes, offset: int) -> None:
        if not fragment:
            return
        corrupt_dir = self.path.with_suffix("") / ".corrupt"
        corrupt_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        corrupt_path = corrupt_dir / f"{self.path.name}.{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S%f')}.tail"
        corrupt_path.write_bytes(fragment)
        corrupt_path.chmod(0o600)
        with self.path.open("r+b") as handle:
            handle.truncate(offset)
            handle.flush()
            os.fsync(handle.fileno())

    def _iter_raw(self, *, repair: bool) -> Iterator[tuple[int, bytes, bool]]:
        if not self.path.exists():
            return
        size = self.path.stat().st_size
        with self.path.open("rb") as handle:
            while True:
                offset = handle.tell()
                line = handle.readline()
                if not line:
                    return
                complete = line.endswith(b"\n")
                is_tail = handle.tell() == size
                if not complete:
                    if repair and is_tail:
                        try:
                            json.loads(line.decode("utf-8"))
                        except (UnicodeDecodeError, json.JSONDecodeError):
                            self._quarantine_tail(line, offset)
                            return
                        with self.path.open("ab") as target:
                            target.write(b"\n")
                            target.flush()
                            os.fsync(target.fileno())
                        line += b"\n"
                        complete = True
                        size += 1
                        handle.seek(size)
                    else:
                        raise TranscriptIntegrityError(f"Incomplete JSONL entry at transcript byte offset {offset}")
                try:
                    json.loads(line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    if repair and is_tail:
                        self._quarantine_tail(line, offset)
                        return
                    raise TranscriptIntegrityError(f"Invalid JSON at transcript byte offset {offset}")
                yield offset, line, complete

    def iter_entries(self, *, repair: bool = False, validate_chain: bool = True) -> Iterator[TranscriptEntry]:
        previous: TranscriptEntry | None = None
        known_ids: set[str] = set()
        version: int | None = None
        for _offset, line, _complete in self._iter_raw(repair=repair) or ():
            try:
                entry = TranscriptEntry.from_dict(json.loads(line.decode("utf-8")))
            except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
                raise TranscriptIntegrityError("Invalid transcript entry") from exc
            if self.session_id and entry.session_id != self.session_id:
                raise TranscriptIntegrityError("Transcript session id does not match its path")
            if version is None:
                version = entry.schema_version
            elif entry.schema_version != version:
                raise TranscriptIntegrityError("Transcript cannot mix schema versions")
            if previous is None:
                if entry.type != "session_start" or entry.parent_id is not None or entry.seq != 0:
                    raise TranscriptIntegrityError("First transcript entry must be session_start seq=0")
            elif validate_chain:
                if entry.seq != previous.seq + 1:
                    raise TranscriptIntegrityError(f"Transcript chain broken at seq {entry.seq}")
                if entry.schema_version in {4, 5, 6} and entry.parent_id != previous.entry_id:
                    raise TranscriptIntegrityError(f"Transcript chain broken at seq {entry.seq}")
                if entry.schema_version >= 7 and entry.parent_id not in known_ids:
                    raise TranscriptIntegrityError(f"Transcript chain broken: logical parent is missing at seq {entry.seq}")
            previous = entry
            known_ids.add(entry.entry_id)
            yield entry

    def read_all(self, *, repair: bool = False) -> list[TranscriptEntry]:
        return list(self.iter_entries(repair=repair))

    def latest(self, *, repair: bool = False) -> TranscriptEntry | None:
        latest: TranscriptEntry | None = None
        for entry in self.iter_entries(repair=repair):
            latest = entry
        return latest

    def latest_of_type(self, entry_type: str, *, repair: bool = False, active: bool = True) -> TranscriptEntry | None:
        latest: TranscriptEntry | None = None
        entries = self.active_entries(repair=repair) if active else self.iter_entries(repair=repair)
        for entry in entries:
            if entry.type == entry_type:
                latest = entry
        return latest

    def messages(self, *, repair: bool = False) -> list[dict[str, Any]]:
        return [dict(entry.payload) for entry in self.active_entries(repair=repair) if entry.type == "message"]

    def active_entries(self, *, repair: bool = False) -> list[TranscriptEntry]:
        return self._active_entries_with_compaction(self.logical_entries(repair=repair))

    def logical_entries(self, *, repair: bool = False) -> list[TranscriptEntry]:
        """Return the current parent lineage without applying compaction hiding."""

        entries = self.read_all(repair=repair)
        if not entries:
            return []
        if entries[0].schema_version == 4:
            return entries
        by_id = {entry.entry_id: entry for entry in entries}
        lineage: list[TranscriptEntry] = []
        current: TranscriptEntry | None = entries[-1]
        visited: set[str] = set()
        while current is not None:
            if current.entry_id in visited:
                raise TranscriptIntegrityError("Transcript logical parent cycle detected")
            visited.add(current.entry_id)
            lineage.append(current)
            current = by_id.get(current.parent_id) if current.parent_id else None
        lineage.reverse()
        return lineage

    def _active_entries_with_compaction(self, entries: list[TranscriptEntry]) -> list[TranscriptEntry]:
        # Older sessions remain inspectable but no longer get an executable
        # compaction projection. This avoids carrying v8 tail semantics into
        # the current runtime.
        if entries and entries[0].schema_version != SCHEMA_VERSION:
            return entries
        boundary = next((entry for entry in reversed(entries) if entry.type == "compact_boundary"), None)
        if boundary is None:
            return entries

        message_by_id = {
            str(entry.payload.get("id") or ""): entry
            for entry in entries
            if entry.seq < boundary.seq and entry.type == "message" and entry.payload.get("id")
        }
        summaries_by_id = {
            str(entry.payload.get("summary_message_id") or ""): entry
            for entry in entries
            if entry.type == "compact_boundary" and entry.payload.get("summary_message_id")
        }
        projection = boundary.payload.get("active_projection")
        if not isinstance(projection, list):
            raise TranscriptIntegrityError("v11 compact boundary is missing active_projection")

        projected_messages: list[TranscriptEntry] = []
        for reference in projection:
            if not isinstance(reference, dict):
                raise TranscriptIntegrityError("Compact projection contains an invalid node")
            kind = str(reference.get("kind") or "")
            if kind == "message":
                message_id = str(reference.get("message_id") or "")
                message = message_by_id.get(message_id)
                if message is None:
                    raise TranscriptIntegrityError(f"Compact projection references missing message: {message_id}")
                projected_messages.append(message)
                continue
            if kind == "summary":
                summary_id = str(reference.get("summary_message_id") or "")
                owner = summaries_by_id.get(summary_id)
                if owner is None:
                    raise TranscriptIntegrityError(f"Compact projection references missing summary: {summary_id}")
                projected_messages.append(self._summary_message_entry(owner))
                continue
            raise TranscriptIntegrityError(f"Compact projection contains unsupported node kind: {kind}")

        tail = [entry for entry in entries if entry.seq > boundary.seq]
        # Compaction replaces old conversational messages, not durable state
        # such as plans, tasks, transactions, or checkpoints.  Older compact
        # boundaries are intentionally hidden; only the latest summary anchors
        # the active projection and the append-only transcript remains auditable.
        state_before_boundary = [
            entry
            for entry in entries
            if entry.seq < boundary.seq
            and entry.type not in {"session_start", "message", "compact_boundary", "microcompact_boundary"}
        ]
        return [*state_before_boundary, boundary, *projected_messages, *tail]

    @staticmethod
    def _summary_message_entry(boundary: TranscriptEntry) -> TranscriptEntry:
        payload = boundary.payload
        summary_id = str(payload.get("summary_message_id") or boundary.entry_id)
        summary = str(payload.get("summary") or "")
        content = str(payload.get("summary_message") or summary)
        return TranscriptEntry(
            schema_version=boundary.schema_version,
            session_id=boundary.session_id,
            entry_id=f"summary:{summary_id}",
            parent_id=boundary.parent_id,
            seq=boundary.seq,
            timestamp=boundary.timestamp,
            type="message",
            payload={
                "id": summary_id,
                "role": "user",
                "content": content,
                "metadata": {
                    "synthetic": True,
                    "source": "compact_summary",
                    "compaction_id": payload.get("compaction_id", boundary.entry_id),
                    "direction": payload.get("direction", "full"),
                    "summary": summary,
                },
            },
        )

    def active_messages(self, *, repair: bool = False) -> list[dict[str, Any]]:
        return [dict(entry.payload) for entry in self.active_entries(repair=repair) if entry.type == "message"]

    def audit(self) -> dict[str, Any]:
        entries = self.read_all(repair=False)
        version = entries[0].schema_version if entries else SCHEMA_VERSION
        return {
            "schema_version": version,
            "legacy": version in LEGACY_SCHEMA_VERSIONS,
            "session_id": self.session_id or (entries[0].session_id if entries else ""),
            "entries": len(entries),
            "head": entries[-1].entry_id if entries else None,
        }


@dataclass(slots=True)
class _WriteRequest:
    operation: str
    entry_type: str = ""
    payload: dict[str, Any] = field(default_factory=dict)
    force_fsync: bool = False
    parent_id: str | None = None
    result: concurrent.futures.Future[Any] = field(default_factory=concurrent.futures.Future)


class TranscriptWriter:
    """Bounded ordered writer backed by one asyncio consumer task.

    The agent loop still has synchronous call sites, so the queue lives on a small
    private event-loop thread. Sync callers block on the request future; async callers
    await the same future without blocking their provider loop.
    """

    def __init__(
        self,
        path: Path,
        session_id: str,
        *,
        workspace: str = "",
        task_list_id: str | None = None,
        provider: str = "",
        model: str = "",
        model_connection_id: str = "",
        create: bool = True,
        queue_size: int = 256,
    ) -> None:
        self.path = path
        self.session_id = session_id
        self.workspace = workspace
        self.task_list_id = task_list_id or session_id
        self.provider = provider
        self.model = model
        self.model_connection_id = model_connection_id
        self.lock_path = path.parent / f".{path.name}.lock"
        self.reader = TranscriptReader(path, session_id)
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            self.path.parent.chmod(0o700)
        except OSError:
            pass
        try:
            self._lifecycle_lock = LifecycleLock(self.lock_path)
        except LockUnavailableError as exc:
            raise TranscriptLockedError(f"Session is already open: {session_id}") from exc
        try:
            entries = self.reader.read_all(repair=True) if path.exists() else []
            if entries and entries[0].schema_version != SCHEMA_VERSION:
                raise TranscriptIntegrityError("legacy read-only transcript cannot be resumed")
            self._tail = entries[-1] if entries else None
            self._logical_head = self._tail
            self._error: BaseException | None = None
            self._closed = False
            self._queue_size = max(1, queue_size)
            self._loop: asyncio.AbstractEventLoop | None = None
            self._queue: asyncio.Queue[_WriteRequest] | None = None
            self._ready = threading.Event()
            self._thread = threading.Thread(target=self._run_loop, name=f"agentlab-transcript-{session_id}", daemon=True)
            self._thread.start()
            self._ready.wait()
            if self._loop is None or self._queue is None:
                raise RuntimeError("Transcript writer failed to start")
            if create and self._tail is None:
                self.append(
                    "session_start",
                    {
                        "workspace": workspace,
                        "task_list_id": self.task_list_id,
                        "provider": provider,
                        "model": model,
                        "model_connection_id": model_connection_id,
                        "created_by_version": __version__,
                        "title": "",
                    },
                    force_fsync=True,
                )
        except BaseException:
            self._lifecycle_lock.close()
            raise

    def _run_loop(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        self._queue = asyncio.Queue(maxsize=self._queue_size)
        self._ready.set()
        try:
            loop.run_until_complete(self._consume())
        finally:
            loop.close()

    async def _consume(self) -> None:
        assert self._queue is not None
        while True:
            request = await self._queue.get()
            try:
                if self._error is not None:
                    raise self._error
                if request.operation == "append":
                    request.result.set_result(self._write_append(request))
                elif request.operation in {"flush", "close"}:
                    self._sync_file()
                    request.result.set_result(None)
                else:  # pragma: no cover - internal invariant
                    raise RuntimeError(f"Unknown transcript operation: {request.operation}")
            except BaseException as exc:
                if self._error is None:
                    self._error = exc
                request.result.set_exception(exc)
            finally:
                self._queue.task_done()
            if request.operation == "close":
                return

    def _write_append(self, request: _WriteRequest) -> TranscriptEntry:
        if request.entry_type not in ENTRY_TYPES:
            raise TranscriptIntegrityError(f"Unsupported transcript record type: {request.entry_type}")
        latest = self._tail
        if latest is None:
            if request.entry_type != "session_start":
                raise TranscriptIntegrityError("The first transcript entry must be session_start")
            parent_id = None
            seq = 0
        else:
            if latest.session_id != self.session_id:
                raise TranscriptIntegrityError("Transcript session id mismatch")
            parent_id = request.parent_id or (self._logical_head.entry_id if self._logical_head is not None else latest.entry_id)
            if request.parent_id and request.parent_id not in {entry.entry_id for entry in self.reader.read_all(repair=False)}:
                raise TranscriptIntegrityError("Transcript branch parent does not exist")
            seq = latest.seq + 1
        entry = TranscriptEntry(
            SCHEMA_VERSION,
            self.session_id,
            str(uuid4()),
            parent_id,
            seq,
            now_iso(),
            request.entry_type,
            request.payload,
        )
        flags = os.O_APPEND | os.O_CREAT | os.O_WRONLY
        fd = os.open(self.path, flags, 0o600)
        try:
            data = (json.dumps(entry.to_dict(), ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
            view = memoryview(data)
            while view:
                written = os.write(fd, view)
                if written <= 0:  # pragma: no cover - defensive OS boundary
                    raise OSError("Transcript append made no progress")
                view = view[written:]
            if request.force_fsync:
                os.fsync(fd)
        finally:
            os.close(fd)
        self._tail = entry
        self._logical_head = entry
        return entry

    def _sync_file(self) -> None:
        if not self.path.exists():
            return
        fd = os.open(self.path, os.O_APPEND | os.O_WRONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def _enqueue(self, request: _WriteRequest, *, allow_error: bool = False) -> concurrent.futures.Future[Any]:
        if self._closed:
            raise RuntimeError("Transcript writer is closed")
        if self._error is not None and not allow_error:
            raise self._error
        assert self._loop is not None and self._queue is not None
        asyncio.run_coroutine_threadsafe(self._queue.put(request), self._loop).result()
        return request.result

    async def _enqueue_async(self, request: _WriteRequest) -> concurrent.futures.Future[Any]:
        if self._closed:
            raise RuntimeError("Transcript writer is closed")
        if self._error is not None:
            raise self._error
        assert self._loop is not None and self._queue is not None
        await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(self._queue.put(request), self._loop))
        return request.result

    def append(self, entry_type: str, payload: dict[str, Any] | None = None, *, force_fsync: bool = False, parent_id: str | None = None) -> TranscriptEntry:
        request = _WriteRequest("append", entry_type, dict(payload or {}), force_fsync, parent_id)
        return self._enqueue(request).result()

    def flush(self) -> None:
        self._enqueue(_WriteRequest("flush")).result()

    async def append_async(self, entry_type: str, payload: dict[str, Any] | None = None, *, force_fsync: bool = False, parent_id: str | None = None) -> TranscriptEntry:
        request = _WriteRequest("append", entry_type, dict(payload or {}), force_fsync, parent_id)
        future = await self._enqueue_async(request)
        return await asyncio.wrap_future(future)

    async def flush_async(self) -> None:
        await asyncio.wrap_future(await self._enqueue_async(_WriteRequest("flush")))

    def close(self) -> None:
        if self._closed:
            return
        try:
            self._enqueue(_WriteRequest("close"), allow_error=True).result()
        finally:
            self._closed = True
            if self._thread.is_alive():
                self._thread.join(timeout=5)
            self._lifecycle_lock.close()

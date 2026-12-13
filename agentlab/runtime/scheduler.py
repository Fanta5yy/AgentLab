"""Session-local durable task scheduler.

The scheduler owns autonomous dispatch; UI layers only subscribe to its events.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable

from agentlab.storage.tasks import Task, TaskClaim, TaskStore


def _now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True, slots=True)
class SchedulerSnapshot:
    running: bool
    paused: bool
    current_task_id: str = ""
    last_event: str = ""
    last_error: str = ""
    dispatched: int = 0
    completed: int = 0
    failed: int = 0


DispatchCallback = Callable[[Task], Awaitable[bool]]
EventCallback = Callable[[str, dict[str, Any]], Awaitable[None]]


class TaskScheduler:
    """One scheduler per session, with deterministic single-worker dispatch."""

    def __init__(
        self,
        store: TaskStore,
        *,
        owner: str = "main",
        dispatch: DispatchCallback | None = None,
        emit: EventCallback | None = None,
        tick_seconds: float = 0.5,
        lease_ttl_seconds: int = 120,
        max_attempts: int = 3,
    ) -> None:
        self.store = store
        self.owner = owner
        self.dispatch = dispatch
        self.emit = emit
        self.tick_seconds = max(0.05, tick_seconds)
        self.lease_ttl_seconds = max(1, lease_ttl_seconds)
        self.max_attempts = max(1, max_attempts)
        self._wake = asyncio.Event()
        self._lock = asyncio.Lock()
        self._task: asyncio.Task[None] | None = None
        self._paused = False
        self._current_task_id = ""
        self._last_event = ""
        self._last_error = ""
        self._dispatched = self._completed = self._failed = 0

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    def snapshot(self) -> SchedulerSnapshot:
        return SchedulerSnapshot(
            self.running,
            self._paused,
            self._current_task_id,
            self._last_event,
            self._last_error,
            self._dispatched,
            self._completed,
            self._failed,
        )

    def start(self) -> None:
        if not self.running:
            self._paused = False
            self._task = asyncio.create_task(self._run(), name="agentlab-task-scheduler")
            self.wake("start")

    async def stop(self) -> None:
        task = self._task
        self._task = None
        if task is not None and not task.done():
            task.cancel()
            # 释放旧会话之前，确保最后一个 tick 不会继续派发或写入。
            await asyncio.gather(task, return_exceptions=True)

    def pause(self, reason: str = "paused") -> None:
        self._paused = True
        self._last_error = reason
        self._last_event = "paused"
        self.wake("pause")

    def resume(self) -> None:
        self._paused = False
        self._last_error = ""
        self._last_event = "resumed"
        self.wake("resume")

    def wake(self, reason: str = "event") -> None:
        self._last_event = reason
        self._wake.set()

    async def _run(self) -> None:
        while True:
            try:
                async with asyncio.timeout(self.tick_seconds):
                    await self._wake.wait()
            except asyncio.TimeoutError:
                pass
            self._wake.clear()
            if self._paused:
                continue
            await self.pump("tick")

    async def pump(self, reason: str = "event") -> TaskClaim | None:
        async with self._lock:
            expired = self.store.requeue_expired(now=_now())
            for task_id in expired:
                await self._emit("task_requeued", {"task_id": task_id, "reason": "lease_expired"})
            if self._current_task_id or self.dispatch is None or self._paused:
                return None
            claim = self.store.claim_next(self.owner, lease_ttl_seconds=self.lease_ttl_seconds)
            if not claim.success or claim.task is None:
                return claim
            task = claim.task
            self._current_task_id = task.id
            self._last_error = ""
            self._dispatched += 1
            await self._emit("task_dispatched", {"task_id": task.id, "task": task.to_dict(), "reason": reason})
            try:
                success = await self.dispatch(task)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                success = False
                self._last_error = str(exc) or exc.__class__.__name__
            scheduler = dict(task.metadata.get("_scheduler") or {})
            lease_id = str(scheduler.get("lease_id") or "")
            attempt = int(scheduler.get("attempt") or 1)
            if success:
                self.store.release_lease(task.id, lease_id, completed=True)
                self._completed += 1
                await self._emit("task_completed", {"task_id": task.id})
            elif attempt >= self.max_attempts:
                self.store.release_lease(task.id, lease_id, error=self._last_error or "dispatch_failed")
                self._failed += 1
                self.pause(self._last_error or "task retry limit reached")
                await self._emit("task_paused", {"task_id": task.id, "attempt": attempt, "reason": self._last_error})
            else:
                delay = 5 * (2 ** max(0, attempt - 1))
                retry_at = _now().replace(microsecond=0)
                from datetime import timedelta

                retry_at += timedelta(seconds=delay)
                self.store.release_lease(
                    task.id, lease_id, error=self._last_error or "dispatch_failed", retry_at=retry_at
                )
                self._failed += 1
                await self._emit(
                    "task_retry_scheduled",
                    {
                        "task_id": task.id,
                        "attempt": attempt,
                        "retry_at": retry_at.isoformat(),
                        "reason": self._last_error,
                    },
                )
            self._current_task_id = ""
            self.wake("dispatch_finished")
            return claim

    async def _emit(self, event: str, payload: dict[str, Any]) -> None:
        if self.emit is not None:
            await self.emit(event, payload)

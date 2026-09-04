from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from agentlab.core.task_scheduler import TaskScheduler
from agentlab.storage.paths import StoragePaths
from agentlab.storage.tasks import TaskStore


@pytest.mark.asyncio
async def test_scheduler_claims_and_completes_runnable_tasks(tmp_path: Path) -> None:
    store = TaskStore(StoragePaths(tmp_path, home=tmp_path / "home"), "session")
    task = store.create(subject="first")
    calls: list[str] = []

    async def dispatch(value):
        calls.append(value.id)
        return True

    scheduler = TaskScheduler(store, dispatch=dispatch, tick_seconds=0.01)
    await scheduler.pump("test")

    assert calls == [task.id]
    assert store.get(task.id).status == "completed"
    assert scheduler.snapshot().completed == 1


@pytest.mark.asyncio
async def test_scheduler_requeues_expired_lease(tmp_path: Path) -> None:
    store = TaskStore(StoragePaths(tmp_path, home=tmp_path / "home"), "session")
    task = store.create(subject="recover")
    claim = store.claim_next("worker", lease_ttl_seconds=1)
    assert claim.success
    scheduler = TaskScheduler(store, dispatch=lambda _: asyncio.sleep(0, result=True))
    # Force expiry through the public metadata update path.
    store.update(task.id, metadata={"_scheduler": {"lease_expires_at": "2000-01-01T00:00:00+00:00"}})
    await scheduler.pump("recovery")
    assert store.get(task.id).status == "completed"


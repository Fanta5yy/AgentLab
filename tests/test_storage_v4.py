from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path

import pytest

from agentlab.storage import ArtifactStore, PlanStore, SessionCatalog, StoragePaths, TaskStore, TransactionStore
from agentlab.storage.transcript import SCHEMA_VERSION, TranscriptIntegrityError, TranscriptLockedError, TranscriptReader, TranscriptWriter


def paths(tmp_path: Path) -> StoragePaths:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    return StoragePaths(workspace, home=tmp_path / "home")


def test_transcript_v4_is_linear_and_append_only(tmp_path: Path) -> None:
    storage = paths(tmp_path)
    writer = TranscriptWriter(storage.transcript_path("session-1"), "session-1", workspace=str(storage.workspace))
    first_prefix = writer.path.read_bytes()
    user = writer.append("message", {"role": "user", "content": "hello"})
    assistant = writer.append("message", {"role": "assistant", "content": "hi"}, force_fsync=True)

    entries = TranscriptReader(writer.path, "session-1").read_all()
    assert entries[0].schema_version == SCHEMA_VERSION
    assert entries[0].type == "session_start"
    assert user.parent_id == entries[0].entry_id
    assert assistant.parent_id == user.entry_id
    assert [item.seq for item in entries] == [0, 1, 2]
    assert writer.path.read_bytes().startswith(first_prefix)


def test_transcript_writer_orders_multiple_producers_and_locks_session(tmp_path: Path) -> None:
    storage = paths(tmp_path)
    writer = TranscriptWriter(storage.transcript_path("session-1"), "session-1", workspace=str(storage.workspace), queue_size=2)
    threads = [threading.Thread(target=writer.append, args=("message", {"role": "user", "content": str(index)})) for index in range(8)]

    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    entries = TranscriptReader(writer.path, "session-1").read_all()
    assert [entry.seq for entry in entries] == list(range(9))
    with pytest.raises(TranscriptLockedError):
        TranscriptWriter(writer.path, "session-1", create=False)
    writer.close()
    reopened = TranscriptWriter(writer.path, "session-1", create=False)
    reopened.close()


def test_transcript_repair_only_truncates_corrupt_tail(tmp_path: Path) -> None:
    storage = paths(tmp_path)
    writer = TranscriptWriter(storage.transcript_path("session-1"), "session-1", workspace=str(storage.workspace))
    writer.append("message", {"role": "user", "content": "hello"})
    with writer.path.open("ab") as handle:
        handle.write(b'{"broken":')

    entries = TranscriptReader(writer.path, "session-1").read_all(repair=True)

    assert len(entries) == 2
    assert list((writer.path.with_suffix("") / ".corrupt").glob("*.tail"))
    assert writer.path.read_bytes().endswith(b"\n")


def test_transcript_repair_preserves_valid_tail_without_newline(tmp_path: Path) -> None:
    storage = paths(tmp_path)
    writer = TranscriptWriter(storage.transcript_path("session-1"), "session-1", workspace=str(storage.workspace))
    writer.append("message", {"role": "user", "content": "hello"})
    writer.close()
    original = writer.path.read_bytes()
    writer.path.write_bytes(original[:-1])

    entries = TranscriptReader(writer.path, "session-1").read_all(repair=True)

    assert len(entries) == 2
    assert entries[-1].payload["content"] == "hello"
    assert writer.path.read_bytes() == original
    assert not (writer.path.with_suffix("") / ".corrupt").exists()


def test_transcript_rejects_middle_corruption(tmp_path: Path) -> None:
    storage = paths(tmp_path)
    path = storage.transcript_path("session-1")
    writer = TranscriptWriter(path, "session-1", workspace=str(storage.workspace))
    writer.append("message", {"role": "user", "content": "hello"})
    lines = path.read_bytes().splitlines(keepends=True)
    path.write_bytes(lines[0] + b"not-json\n" + lines[1])

    with pytest.raises(TranscriptIntegrityError):
        TranscriptReader(path, "session-1").read_all(repair=True)


@pytest.mark.parametrize("field,value", [("seq", 8), ("parent_id", "wrong-parent")])
def test_transcript_rejects_broken_linear_chain(tmp_path: Path, field: str, value: object) -> None:
    storage = paths(tmp_path)
    path = storage.transcript_path("session-1")
    writer = TranscriptWriter(path, "session-1", workspace=str(storage.workspace))
    writer.append("message", {"role": "user", "content": "hello"})
    writer.close()
    lines = path.read_text(encoding="utf-8").splitlines()
    changed = json.loads(lines[1])
    changed[field] = value
    path.write_text(lines[0] + "\n" + json.dumps(changed) + "\n", encoding="utf-8")

    with pytest.raises(TranscriptIntegrityError, match="chain broken"):
        TranscriptReader(path, "session-1").read_all()


def test_v9_compact_boundary_replays_explicit_projection(tmp_path: Path) -> None:
    storage = paths(tmp_path)
    writer = TranscriptWriter(storage.transcript_path("session-1"), "session-1", workspace=str(storage.workspace))
    writer.append("message", {"id": "old", "role": "user", "content": "old"})
    retained = writer.append("message", {"id": "recent", "role": "assistant", "content": "recent"})
    writer.append(
        "compact_boundary",
        {
            "summary": "old was handled",
            "summary_message": "summary message",
            "summary_message_id": "summary-1",
            "direction": "from",
            "active_projection": [
                {"kind": "message", "message_id": "recent"},
                {"kind": "summary", "summary_message_id": "summary-1"},
            ],
        },
    )
    writer.append("message", {"role": "user", "content": "new"})

    active = TranscriptReader(writer.path, "session-1").active_messages()

    assert [message["content"] for message in active] == ["recent", "summary message", "new"]


def test_catalog_is_project_scoped(tmp_path: Path) -> None:
    storage = paths(tmp_path)
    writer = TranscriptWriter(storage.transcript_path("session-1"), "session-1", workspace=str(storage.workspace))
    writer.append("message", {"role": "user", "content": "catalog title"})
    summaries = SessionCatalog(storage).list()

    assert [item.session_id for item in summaries] == ["session-1"]
    assert summaries[0].title == "catalog title"


def test_catalog_excludes_subagent_transcripts(tmp_path: Path) -> None:
    storage = paths(tmp_path)
    parent = TranscriptWriter(storage.transcript_path("session-1"), "session-1", workspace=str(storage.workspace))
    child_path = storage.session_root("session-1") / "subagents" / "agent-1.jsonl"
    child = TranscriptWriter(child_path, "agent-1", workspace=str(storage.workspace), task_list_id="session-1")

    summaries = SessionCatalog(storage).list()

    assert [item.session_id for item in summaries] == ["session-1"]
    child.close()
    parent.close()


def test_task_store_uses_per_task_files_and_symmetric_dependencies(tmp_path: Path) -> None:
    storage = paths(tmp_path)
    tasks = TaskStore(storage, "session-1")
    first = tasks.create(subject="Foundation", active_form="Building foundation")
    second = tasks.create(subject="Integration")
    updated = tasks.update(second.id, add_blocked_by=[first.id])

    assert updated.blocked_by == [first.id]
    assert tasks.get(first.id).blocks == [second.id]
    with pytest.raises(ValueError, match="blocked by"):
        tasks.update(second.id, status="in_progress")
    tasks.update(first.id, status="completed")
    assert tasks.update(second.id, status="in_progress").status == "in_progress"
    assert json.loads(storage.task_path("session-1", second.id).read_text(encoding="utf-8"))["activeForm"] == ""


def test_task_store_rejects_cycles_and_never_reuses_ids(tmp_path: Path) -> None:
    storage = paths(tmp_path)
    tasks = TaskStore(storage, "session-1")
    first = tasks.create(subject="One")
    second = tasks.create(subject="Two")
    tasks.update(second.id, add_blocked_by=[first.id])
    with pytest.raises(ValueError, match="cycle"):
        tasks.update(first.id, add_blocked_by=[second.id])
    storage.task_path("session-1", second.id).unlink()
    assert tasks.create(subject="Three").id == "3"


def test_task_store_serializes_concurrent_creates(tmp_path: Path) -> None:
    storage = paths(tmp_path)
    tasks = TaskStore(storage, "session-1")
    created: list[str] = []
    failures: list[BaseException] = []

    def create(index: int) -> None:
        try:
            created.append(tasks.create(subject=f"Task {index}").id)
        except BaseException as exc:  # pragma: no cover - asserted below
            failures.append(exc)

    threads = [threading.Thread(target=create, args=(index,)) for index in range(12)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert failures == []
    assert sorted(map(int, created)) == list(range(1, 13))


def test_task_store_recovers_journal_idempotently_and_rejects_bad_ids(tmp_path: Path) -> None:
    storage = paths(tmp_path)
    tasks = TaskStore(storage, "session-1")
    task = tasks.create(subject="Before")
    updated = task.to_dict()
    updated["subject"] = "Recovered"
    tasks.journal_path.write_text(json.dumps({"writes": [{"task_id": task.id, "value": updated}]}) + "\n", encoding="utf-8")

    recovered = TaskStore(storage, "session-1")
    assert recovered.get(task.id).subject == "Recovered"
    assert not recovered.journal_path.exists()
    assert TaskStore(storage, "session-1").get(task.id).subject == "Recovered"

    recovered.journal_path.write_text(json.dumps({"writes": [{"task_id": "../escape", "value": updated}]}) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="cannot be recovered"):
        TaskStore(storage, "session-1")


def test_plan_and_artifact_stores_are_global_and_content_addressed(tmp_path: Path) -> None:
    storage = paths(tmp_path)
    plan_store = PlanStore(storage)
    plan = plan_store.create()
    plan = plan_store.write(plan.slug, "# Plan\n\nDo the work.")
    artifacts = ArtifactStore(storage, "session-1")
    first = artifacts.put(b"same", display_name="one.txt")
    second = artifacts.put(b"same", display_name="two.txt")

    assert plan.path.parent == storage.plans_root
    assert plan_store.verify(plan.slug, plan.sha256)
    with pytest.raises(PermissionError):
        plan_store.write(plan.slug, "changed", approved=True)
    plan_store.seal(plan.slug)
    with pytest.raises(PermissionError):
        plan_store.write(plan.slug, "changed")
    assert first.sha256 == second.sha256
    assert len(list(artifacts.root.iterdir())) == 1
    assert os.stat(storage.root).st_mode & 0o777 == 0o700
    assert os.stat(artifacts.path_for(first.sha256)).st_mode & 0o777 == 0o600


def test_transaction_undo_validates_after_digest(tmp_path: Path) -> None:
    storage = paths(tmp_path)
    target = storage.workspace / "hello.txt"
    target.write_text("after", encoding="utf-8")
    transactions = TransactionStore(storage, "session-1")
    transaction = transactions.record(
        "apply",
        [
            {
                "path": "hello.txt",
                "before_exists": True,
                "before_content": "before",
                "after_exists": True,
                "after_digest": hashlib.sha256(b"after").hexdigest(),
            }
        ],
    )

    transactions.undo(transaction.transaction_id)

    assert target.read_text(encoding="utf-8") == "before"
    assert transactions.get(transaction.transaction_id).status == "undone"


def test_transaction_undo_refuses_later_changes(tmp_path: Path) -> None:
    storage = paths(tmp_path)
    target = storage.workspace / "hello.txt"
    target.write_text("changed later", encoding="utf-8")
    transactions = TransactionStore(storage, "session-1")
    transaction = transactions.record(
        "apply",
        [{"path": "hello.txt", "before_exists": False, "after_exists": True, "after_digest": hashlib.sha256(b"after").hexdigest()}],
    )

    with pytest.raises(RuntimeError, match="changed after apply"):
        transactions.undo(transaction.transaction_id)

    assert target.read_text(encoding="utf-8") == "changed later"

from __future__ import annotations

from pathlib import Path

from agentlab.session import SessionStore


def test_session_jsonl_roundtrip(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    store.append("message", {"role": "user", "content": "hello"})
    store.append("message", {"role": "assistant", "content": "hi"})

    restored = SessionStore(tmp_path, store.session_id)
    assert [message["content"] for message in restored.messages()] == ["hello", "hi"]
    assert store.session_id in SessionStore.list_sessions(tmp_path)


def test_checkpoint_restore_and_rewind(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    file_path = tmp_path / "hello.txt"
    file_path.write_text("before", encoding="utf-8")

    checkpoint_id = store.checkpoint("write_file:hello.txt", ["hello.txt"])
    file_path.write_text("after", encoding="utf-8")
    store.restore_checkpoint(checkpoint_id)
    assert file_path.read_text(encoding="utf-8") == "before"

    store.append("message", {"role": "user", "content": "one"})
    store.append("message", {"role": "assistant", "content": "two"})
    store.rewind_conversation(1)
    assert [event.payload["content"] for event in store.load() if event.type == "message"] == ["one"]


def test_rewind_keeps_non_message_events(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    store.append("ui_event", {"event": "run_started", "run_id": "r1"})
    store.append("message", {"role": "user", "content": "one"})
    store.append("message", {"role": "assistant", "content": "two"})
    store.rewind_conversation(1)
    events = store.load()
    assert any(event.type == "ui_event" for event in events)
    assert [event.payload["content"] for event in events if event.type == "message"] == ["one"]


def test_compaction_roundtrip_and_active_messages(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    first = store.append_message({"role": "user", "content": "old request"}).payload["id"]
    second = store.append_message({"role": "assistant", "content": "recent answer"}).payload["id"]

    store.append_compaction(
        {
            "strategy": "local",
            "focus": "recent",
            "summary": "old request was handled",
            "source_message_ids": [first],
            "retained_message_ids": [second],
            "before_tokens": 20,
            "after_tokens": 8,
        }
    )

    restored = SessionStore(tmp_path, store.session_id)
    compaction = restored.latest_compaction()
    assert compaction is not None
    assert compaction.summary == "old request was handled"
    assert compaction.retained_message_ids == [second]
    assert [message["content"] for message in restored.active_messages_after_compaction()] == ["recent answer"]


def test_legacy_context_summary_is_compaction_compatible(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    store.append_context_summary({"summary": "legacy summary"})

    compaction = store.latest_compaction()
    assert compaction is not None
    assert compaction.strategy == "legacy"
    assert store.latest_context_summary() == "legacy summary"


def test_messages_get_stable_metadata_for_old_payloads(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    store.append("message", {"role": "tool", "name": "read_file", "tool_call_id": "call-1", "content": "hello"})

    message = store.messages()[0]
    assert message["id"]
    assert message["char_count"] == 5
    assert message["estimated_tokens"] >= 1
    assert message["metadata"]["tool_name"] == "read_file"


def test_task_events_replay_latest_snapshot(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    store.append_task_event({"id": "task-1", "subject": "Inspect", "status": "pending", "owner": "main"})
    store.append_task_event({"id": "task-1", "subject": "Inspect", "status": "completed", "owner": "main"})
    store.append_task_event({"id": "task-2", "subject": "Review", "status": "cancelled", "owner": "explore:one"})

    restored = SessionStore(tmp_path, store.session_id)
    tasks = restored.latest_tasks()

    assert [task.id for task in tasks] == ["task-1", "task-2"]
    assert tasks[0].status.value == "completed"
    assert tasks[1].owner == "explore:one"

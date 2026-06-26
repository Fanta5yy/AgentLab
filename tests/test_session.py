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

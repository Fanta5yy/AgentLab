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


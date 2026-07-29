from __future__ import annotations

import json
from pathlib import Path

from agentlab.storage import PromptHistoryStore, StoragePaths


def test_prompt_history_is_workspace_scoped_and_preserves_mode(tmp_path: Path) -> None:
    first = StoragePaths(tmp_path / "one", home=tmp_path / "home")
    second = StoragePaths(tmp_path / "two", home=tmp_path / "home")
    first_store = PromptHistoryStore(first)
    second_store = PromptHistoryStore(second)

    first_store.append("inspect @README.md", mode="prompt", session_id="session-1")
    first_store.append("!pytest -q", mode="shell", session_id="session-2")

    assert [(item.text, item.mode) for item in first_store.read()] == [
        ("inspect @README.md", "prompt"),
        ("!pytest -q", "shell"),
    ]
    assert second_store.read() == []


def test_prompt_history_ignores_malformed_records(tmp_path: Path) -> None:
    paths = StoragePaths(tmp_path / "workspace", home=tmp_path / "home")
    store = PromptHistoryStore(paths)
    store.path.parent.mkdir(parents=True, exist_ok=True)
    store.path.write_text(
        "not json\n"
        + json.dumps({"text": "bad mode", "mode": "unknown"})
        + "\n"
        + json.dumps({"text": "good", "mode": "prompt", "session_id": "s", "created_at": "now"})
        + "\n",
        encoding="utf-8",
    )

    assert [entry.text for entry in store.read()] == ["good"]


def test_prompt_history_keeps_raw_whitespace_and_skips_blank(tmp_path: Path) -> None:
    store = PromptHistoryStore(StoragePaths(tmp_path / "workspace", home=tmp_path / "home"))

    assert store.append("  keep surrounding whitespace  ", mode="prompt", session_id="s") is not None
    assert store.append("   ", mode="prompt", session_id="s") is None
    assert [entry.text for entry in store.read()] == ["  keep surrounding whitespace  "]


def test_prompt_history_collapses_only_consecutive_same_mode_entries(tmp_path: Path) -> None:
    store = PromptHistoryStore(StoragePaths(tmp_path / "workspace", home=tmp_path / "home"))

    first = store.append("same", mode="prompt", session_id="one")
    duplicate = store.append("same", mode="prompt", session_id="two")
    store.append("same", mode="shell", session_id="three")
    store.append("other", mode="prompt", session_id="four")
    store.append("same", mode="prompt", session_id="five")

    assert duplicate == first
    assert [(item.text, item.mode) for item in store.read()] == [
        ("same", "prompt"),
        ("same", "shell"),
        ("other", "prompt"),
        ("same", "prompt"),
    ]

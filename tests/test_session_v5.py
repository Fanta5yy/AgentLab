from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentlab.session.models import SESSION_SCHEMA_VERSION
from agentlab.session.session import SessionRuntime
from agentlab.storage.transcript import TranscriptIntegrityError, TranscriptReader, TranscriptWriter
from agentlab.workspace.mutations import FileMutationError, ReadStateCache, commit_prepared, prepare_write


def runtime(tmp_path: Path) -> SessionRuntime:
    return SessionRuntime(tmp_path, storage_home=tmp_path / "home")


def test_session_v11_branches_parent_chain_and_keeps_abandoned_audit(tmp_path: Path) -> None:
    session = runtime(tmp_path)
    first = session.append_message({"role": "user", "content": "first"})
    checkpoint = session.create_checkpoint(first, permission_mode="auto")
    session.append_message({"role": "assistant", "content": "old branch"})

    result = session.rewind_checkpoint(checkpoint.checkpoint_id, restore_code=False, restore_conversation=True)
    session.append_message({"role": "assistant", "content": "new branch"})

    assert SESSION_SCHEMA_VERSION == 11
    assert [message["content"] for message in session.messages()] == ["new branch"]
    assert result["logical_entry_id"]
    assert result["replay_input"] == "first"
    all_messages = [entry.payload["content"] for entry in session.reader.read_all() if entry.type == "message"]
    assert all_messages == ["first", "old branch", "new branch"]
    session.close()


def test_shell_sandbox_retry_audit_is_persisted(tmp_path: Path) -> None:
    session = runtime(tmp_path)
    session.append(
        "shell_sandbox_retry",
        {
            "tool_call_id": "bash-1",
            "command": "git status --short",
            "first_result": {"status": "error", "outcome": "sandbox_blocked"},
            "upgrade": {"eligible": True, "reason": "read-only fallback"},
            "approval": {"source": "auto_reviewer", "approved": True},
            "grant": "shell-retry-test",
            "second_result": {"status": "ok", "outcome": "success"},
        },
        force_fsync=True,
    )

    events = [entry for entry in session.reader.iter_entries() if entry.type == "shell_sandbox_retry"]
    assert len(events) == 1
    assert events[0].payload["approval"] == {"source": "auto_reviewer", "approved": True}
    assert events[0].payload["second_result"]["outcome"] == "success"
    session.close()


def test_conversation_rewind_does_not_read_or_overwrite_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    session = runtime(tmp_path)
    first = session.append_message({"role": "user", "content": "first"})
    checkpoint = session.create_checkpoint(first, permission_mode="default")
    (tmp_path / "external.txt").write_text("external", encoding="utf-8")

    def fail_snapshot(*_args, **_kwargs):
        raise AssertionError("conversation rewind must not inspect workspace")

    monkeypatch.setattr("agentlab.session.rewind.snapshot_file", fail_snapshot)
    result = session.rewind_checkpoint(checkpoint.checkpoint_id, restore_code=False, restore_conversation=True)
    assert result["logical_entry_id"]
    assert result["replay_input"] == "first"
    assert (tmp_path / "external.txt").read_text(encoding="utf-8") == "external"
    session.close()


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"role": "user", "content": "plain"}, "plain"),
        (
            {
                "role": "user",
                "content": "inspect @config.py\n<workspace_file>expanded</workspace_file>",
                "metadata": {"display_text": "inspect @config.py"},
            },
            "inspect @config.py",
        ),
        (
            {
                "role": "user",
                "content": "Follow the workflow instructions",
                "metadata": {"display_text": "/review auth", "slash_command": "review"},
            },
            "/review auth",
        ),
        ({"role": "user", "content": "!git status --short", "metadata": {"source": "shell"}}, "!git status --short"),
    ],
)
def test_conversation_rewind_returns_user_visible_input(tmp_path: Path, payload: dict[str, object], expected: str) -> None:
    session = runtime(tmp_path)
    message = session.append_message(payload)
    checkpoint = session.create_checkpoint(message, permission_mode="default")

    result = session.rewind_checkpoint(checkpoint.checkpoint_id, restore_code=False, restore_conversation=True)

    assert result["replay_input"] == expected
    assert session.messages() == []
    session.close()


def test_code_only_rewind_does_not_branch_or_return_replay_input(tmp_path: Path) -> None:
    session = runtime(tmp_path)
    message = session.append_message({"role": "user", "content": "keep this conversation"})
    checkpoint = session.create_checkpoint(message, permission_mode="default")
    session.append_message({"role": "assistant", "content": "original response"})

    result = session.rewind_checkpoint(checkpoint.checkpoint_id, restore_code=False, restore_conversation=False)

    assert "replay_input" not in result
    assert [message["content"] for message in session.messages()] == ["keep this conversation", "original response"]
    session.close()


def test_conversation_rewind_before_a_compact_boundary_excludes_the_selected_message(tmp_path: Path) -> None:
    session = runtime(tmp_path)
    message = session.append_message({"role": "user", "content": "summarize this turn"})
    checkpoint = session.create_checkpoint(message, permission_mode="default")
    session.append_message({"role": "assistant", "content": "completed"})
    session.append_compaction({"summary": "turn summary", "source_message_ids": [message.payload["id"]]})

    result = session.rewind_checkpoint(checkpoint.checkpoint_id, restore_code=False, restore_conversation=True)

    assert result["replay_input"] == "summarize this turn"
    assert session.messages() == []
    session.close()


def test_rewind_restores_code_and_rejects_external_conflict(tmp_path: Path) -> None:
    session = runtime(tmp_path)
    first = session.append_message({"role": "user", "content": "create"})
    checkpoint = session.create_checkpoint(first, permission_mode="acceptEdits")
    plan = prepare_write(tmp_path, file_path="a.txt", content="one", read_cache=ReadStateCache())
    commit_prepared(plan, session=session, read_cache=ReadStateCache())
    second = session.append_message({"role": "user", "content": "next"})
    second_checkpoint = session.create_checkpoint(second, permission_mode="auto")
    cache = ReadStateCache()
    from agentlab.workspace.mutations import ReadReceipt, snapshot_file

    cache.register(ReadReceipt(snapshot_file(tmp_path, "a.txt").version, True))
    update = prepare_write(tmp_path, file_path="a.txt", content="two", read_cache=cache)
    commit_prepared(update, session=session, read_cache=cache)

    restored = session.rewind_checkpoint(second_checkpoint.checkpoint_id, restore_code=True, restore_conversation=False)
    assert restored["transaction_id"]
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "one"
    (tmp_path / "a.txt").write_text("external", encoding="utf-8")
    with pytest.raises(FileMutationError) as raised:
        session.rewind_checkpoint(checkpoint.checkpoint_id, restore_code=True, restore_conversation=False)
    assert raised.value.error_type == "rewind_conflict"
    session.close()


@pytest.mark.parametrize("schema_version", [4, 5])
def test_legacy_transcript_is_viewable_but_writer_refuses_resume(tmp_path: Path, schema_version: int) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    path = tmp_path / "legacy.jsonl"
    start = {
        "schema_version": schema_version,
        "session_id": "legacy",
        "entry_id": "start",
        "parent_id": None,
        "seq": 0,
        "timestamp": "2025-01-01T00:00:00+00:00",
        "type": "session_start",
        "payload": {"workspace": str(workspace)},
    }
    message = {
        "schema_version": schema_version,
        "session_id": "legacy",
        "entry_id": "message",
        "parent_id": "start",
        "seq": 1,
        "timestamp": "2025-01-01T00:00:01+00:00",
        "type": "message",
        "payload": {"role": "user", "content": "legacy"},
    }
    path.write_text(json.dumps(start) + "\n" + json.dumps(message) + "\n", encoding="utf-8")

    assert TranscriptReader(path, "legacy").messages() == [message["payload"]]
    with pytest.raises(TranscriptIntegrityError, match="legacy read-only"):
        TranscriptWriter(path, "legacy", create=False)


def test_load_skips_orphaned_run_started_after_legacy_rewind(tmp_path: Path) -> None:
    """A pre-fix rewind that branched at the run_started header must not
    replay that orphaned header as a ghost user row on load()."""
    from agentlab.core.models import AgentEvent

    session = runtime(tmp_path)
    started = session.append_runtime_event(
        AgentEvent(event="run_started", run_id="run-1", payload={"user_text": "make change", "model": "test-model"})
    )
    message = session.append_message({"role": "user", "content": "make change"})
    checkpoint = session.create_checkpoint(message, permission_mode="default")
    session.append_message({"role": "assistant", "content": "old result"})
    session.append_runtime_event(
        AgentEvent(
            event="run_finished",
            run_id="run-1",
            payload={"final_text": "old result", "tool_steps": 0, "model_calls": 1, "verifications": 0, "stop_reason": "success", "usage": {}},
        )
    )
    session.finalize_checkpoint(checkpoint.checkpoint_id)
    # Simulate the pre-fix branch point: rewind_event.parent == run_started.
    session.writer.append(
        "rewind_event",
        {
            "checkpoint_id": checkpoint.checkpoint_id,
            "message_id": checkpoint.message_id,
            "restore_code": False,
            "restore_conversation": True,
            "transaction_id": "",
            "permission_mode": "default",
            "external_effects_preserved": True,
        },
        parent_id=started.entry_id,
        force_fsync=True,
    )
    assert [event.type for event in session.load()] == ["rewind_event"]
    session.close()


def test_load_keeps_legitimate_run_started(tmp_path: Path) -> None:
    """A normal run_started header is not a rewind_event parent, so load()
    must keep it (guard against over-filtering)."""
    from agentlab.core.models import AgentEvent

    session = runtime(tmp_path)
    session.append_runtime_event(
        AgentEvent(event="run_started", run_id="run-1", payload={"user_text": "make change"})
    )
    session.append_message({"role": "user", "content": "make change"})
    assert any(
        event.type == "runtime_event" and event.payload.get("event") == "run_started"
        for event in session.load()
    )
    session.close()

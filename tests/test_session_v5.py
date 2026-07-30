from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentlab.core.file_mutations import FileMutationError, ReadStateCache, commit_prepared, prepare_write
from agentlab.session_runtime import SESSION_SCHEMA_VERSION, SessionRuntime
from agentlab.storage.transcript import TranscriptIntegrityError, TranscriptReader, TranscriptWriter


def runtime(tmp_path: Path) -> SessionRuntime:
    return SessionRuntime(tmp_path, storage_home=tmp_path / "home")


def test_session_v9_branches_parent_chain_and_keeps_abandoned_audit(tmp_path: Path) -> None:
    session = runtime(tmp_path)
    first = session.append_message({"role": "user", "content": "first"})
    checkpoint = session.create_checkpoint(first, permission_mode="auto")
    session.append_message({"role": "assistant", "content": "old branch"})

    result = session.rewind_checkpoint(checkpoint.checkpoint_id, restore_code=False, restore_conversation=True)
    session.append_message({"role": "assistant", "content": "new branch"})

    assert SESSION_SCHEMA_VERSION == 9
    assert [message["content"] for message in session.messages()] == ["first", "new branch"]
    assert result["logical_entry_id"]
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

    monkeypatch.setattr("agentlab.session_runtime.snapshot_file", fail_snapshot)
    result = session.rewind_checkpoint(checkpoint.checkpoint_id, restore_code=False, restore_conversation=True)
    assert result["logical_entry_id"]
    assert (tmp_path / "external.txt").read_text(encoding="utf-8") == "external"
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
    from agentlab.core.file_mutations import ReadReceipt, snapshot_file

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

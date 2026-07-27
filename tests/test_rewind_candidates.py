from __future__ import annotations

from pathlib import Path

from agentlab.core.file_mutations import ReadStateCache, commit_prepared, prepare_write
from agentlab.session_runtime import SessionRuntime


def test_rewind_candidates_report_frozen_net_diff_without_reading_workspace(tmp_path: Path, monkeypatch) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    session = SessionRuntime(workspace, storage_home=tmp_path / "home")
    first = session.append_message({"role": "user", "content": "expanded", "metadata": {"display_text": "create file"}})
    checkpoint = session.create_checkpoint(first, permission_mode="default")
    cache = ReadStateCache()
    prepared = prepare_write(workspace, file_path="a.py", content="one\ntwo\n", read_cache=cache)
    commit_prepared(prepared, session=session, read_cache=cache)
    session.finalize_checkpoint(checkpoint.checkpoint_id)
    second = session.append_message({"role": "user", "content": "inspect"})
    second_checkpoint = session.create_checkpoint(second, permission_mode="default")
    session.finalize_checkpoint(second_checkpoint.checkpoint_id)

    monkeypatch.setattr("agentlab.session_runtime.snapshot_file", lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("workspace read")))
    candidates = session.list_rewind_candidates()

    assert [item.prompt for item in candidates] == ["inspect", "create file"]
    assert candidates[1].changed_files == 1
    assert candidates[1].additions == 2
    assert candidates[1].deletions == 0
    assert candidates[0].has_code_changes is False


def test_rewind_candidates_count_final_net_state_after_repeated_edits(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    session = SessionRuntime(workspace, storage_home=tmp_path / "home")
    message = session.append_message({"role": "user", "content": "iterate"})
    checkpoint = session.create_checkpoint(message, permission_mode="default")
    cache = ReadStateCache()
    first = prepare_write(workspace, file_path="a.py", content="one\n", read_cache=cache)
    commit_prepared(first, session=session, read_cache=cache)
    second = prepare_write(workspace, file_path="a.py", content="one\ntwo\nthree\n", read_cache=cache)
    commit_prepared(second, session=session, read_cache=cache)
    session.finalize_checkpoint(checkpoint.checkpoint_id)

    candidate = session.list_rewind_candidates()[0]
    assert candidate.changed_files == 1
    assert candidate.additions == 3
    assert candidate.deletions == 0


def test_rewind_candidates_follow_active_branch_after_rewind_and_compaction(tmp_path: Path) -> None:
    session = SessionRuntime(tmp_path, storage_home=tmp_path / "home")
    first = session.append_message({"role": "user", "content": "first"})
    first_checkpoint = session.create_checkpoint(first, permission_mode="default")
    session.finalize_checkpoint(first_checkpoint.checkpoint_id)
    abandoned = session.append_message({"role": "user", "content": "abandoned"})
    abandoned_checkpoint = session.create_checkpoint(abandoned, permission_mode="default")
    session.finalize_checkpoint(abandoned_checkpoint.checkpoint_id)
    session.rewind_checkpoint(first_checkpoint.checkpoint_id, restore_code=False, restore_conversation=True)
    active = session.append_message({"role": "user", "content": "active"})
    active_checkpoint = session.create_checkpoint(active, permission_mode="default")
    session.finalize_checkpoint(active_checkpoint.checkpoint_id)
    session.append_compaction({"source_message_ids": [first.payload["id"]], "retained_message_ids": [active.payload["id"]]})

    assert [candidate.prompt for candidate in session.list_rewind_candidates()] == ["active", "first"]

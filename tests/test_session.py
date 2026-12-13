from __future__ import annotations

import hashlib
import json
from pathlib import Path
from uuid import UUID

import pytest

from agentlab.core.models import AgentEvent, AgentRunRecord, AgentWorkerStatus
from agentlab.session.models import SESSION_SCHEMA_VERSION, ApplyTransactionFile
from agentlab.session.session import SessionRuntime
from agentlab.shell.jobs import ShellJobRecord
from agentlab.storage import StoragePaths
from agentlab.storage.transcript import TranscriptIntegrityError, TranscriptReader


def runtime(tmp_path: Path, session_id: str | None = None) -> SessionRuntime:
    workspace = tmp_path / "workspace"
    workspace.mkdir(exist_ok=True)
    return SessionRuntime(workspace, session_id, storage_home=tmp_path / "home")


def test_runtime_writes_only_user_scoped_session_v11(tmp_path: Path) -> None:
    session = runtime(tmp_path)
    session.append_message({"role": "user", "content": "hello"})

    assert session.schema_version == SESSION_SCHEMA_VERSION == 11
    assert str(UUID(session.session_id)) == session.session_id
    assert session.transcript_path == session.paths.project_root / f"{session.session_id}.jsonl"
    header = TranscriptReader(session.transcript_path, session.session_id).read_all()[0]
    assert header.payload["workspace"] == str(session.cwd)
    assert header.payload["task_list_id"] == session.session_id
    assert header.payload["created_by_version"]


def test_runtime_resume_and_catalog_use_v9_transcript(tmp_path: Path) -> None:
    session = runtime(tmp_path)
    session.append_message({"role": "user", "content": "explain storage"})
    session.append_message({"role": "assistant", "content": "done"})
    session.set_title("Session v9")
    session.close()

    restored = runtime(tmp_path, session.session_id)
    summaries = SessionRuntime.list_session_summaries(session.cwd, storage_home=tmp_path / "home")

    assert [message["content"] for message in restored.messages()] == ["explain storage", "done"]
    assert summaries[0].title == "Session v9"
    assert summaries[0].event_count == 4


def test_model_selection_is_stored_as_session_metadata_and_projects_on_resume(tmp_path: Path) -> None:
    session = runtime(tmp_path)
    session.append("model_selection", {"provider": "deepseek", "model": "deepseek-v4-pro", "effort": "high"})
    session_id = session.session_id
    session.close()

    entries = TranscriptReader(session.transcript_path, session_id).read_all()
    assert entries[-1].type == "session_metadata"
    assert entries[-1].payload == {
        "kind": "model_selection",
        "provider": "deepseek",
        "model": "deepseek-v4-pro",
        "effort": "high",
    }
    restored = runtime(tmp_path, session_id)
    assert restored.load()[-1].type == "model_selection"


def test_runtime_rejects_invalid_transcript_data(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    paths = StoragePaths(workspace, home=tmp_path / "home")
    paths.ensure_roots()
    path = paths.transcript_path("bad")
    path.write_text(json.dumps({"type": "message", "payload": {}}) + "\n", encoding="utf-8")

    with pytest.raises(TranscriptIntegrityError, match="v4"):
        SessionRuntime(workspace, "bad", storage_home=tmp_path / "home")


def test_full_compaction_replaces_all_active_history_without_rewriting(tmp_path: Path) -> None:
    session = runtime(tmp_path)
    old = session.append_message({"role": "user", "content": "old"}).payload["id"]
    session.append_message({"role": "assistant", "content": "recent"})
    prefix = session.transcript_path.read_bytes()

    session.append_compaction(
        {"summary": "old summarized", "source_message_ids": [old]}
    )
    session.append_message({"role": "user", "content": "new"})

    assert session.transcript_path.read_bytes().startswith(prefix)
    active = session.active_messages_after_compaction()
    assert [message["role"] for message in active] == ["user", "user"]
    assert "old summarized" in active[0]["content"]
    assert "recent" not in active[0]["content"]
    assert active[1]["content"] == "new"
    assert session.latest_compaction().summary == "old summarized"


def test_plan_state_survives_approval_compaction_and_resume(tmp_path: Path) -> None:
    session = runtime(tmp_path)
    entered = session.enter_plan_mode()
    session.plans.write(entered.slug, "# Durable plan\n\nValidate after restart.")
    approved = session.review_plan(approved=True)
    session.append_message({"role": "user", "content": "old"})
    session.append_compaction({"summary": "continue execution", "source_message_ids": []})
    session.close()

    restored = runtime(tmp_path, session.session_id)
    injections = restored.context_injections()

    assert restored.latest_approved_plan().slug == approved.slug
    assert any("Validate after restart" in item["content"] for item in injections)
    assert any(entry.type == "plan_file_reference" for entry in restored.reader.read_all())


def test_approved_plan_hash_mismatch_falls_back_to_transcript(tmp_path: Path) -> None:
    session = runtime(tmp_path)
    entered = session.enter_plan_mode()
    approved_markdown = "# Approved\n\nUse the durable transcript copy."
    session.plans.write(entered.slug, approved_markdown)
    session.review_plan(approved=True)
    session.append_compaction({"summary": "continue", "source_message_ids": []})
    plan_path = session.plans.read(entered.slug).path
    plan_path.chmod(0o600)
    plan_path.write_text("tampered", encoding="utf-8")

    restored = session.latest_approved_plan()
    injections = session.context_injections()

    assert restored.markdown == approved_markdown
    assert "hash mismatch" in restored.integrity_warning
    assert approved_markdown in injections[0]["content"]
    assert "Integrity warning" in injections[0]["content"]


def test_missing_approved_plan_file_falls_back_to_transcript(tmp_path: Path) -> None:
    session = runtime(tmp_path)
    entered = session.enter_plan_mode()
    approved_markdown = "# Approved\n\nRecover this exact plan."
    session.plans.write(entered.slug, approved_markdown)
    session.review_plan(approved=True)
    session.append_compaction({"summary": "continue", "source_message_ids": []})
    session.plans.read(entered.slug).path.unlink()

    restored = session.latest_approved_plan()
    injections = session.context_injections()

    assert restored.markdown == approved_markdown
    assert "file is missing" in restored.integrity_warning
    assert approved_markdown in injections[0]["content"]


def test_missing_active_plan_draft_stops_recovery(tmp_path: Path) -> None:
    session = runtime(tmp_path)
    entered = session.enter_plan_mode()
    session.plans.read(entered.slug).path.unlink()

    with pytest.raises(RuntimeError, match="Active plan draft is missing"):
        session.latest_plan()


def test_rejected_plan_remains_editable_and_in_plan_mode(tmp_path: Path) -> None:
    session = runtime(tmp_path)
    entered = session.enter_plan_mode()
    session.plans.write(entered.slug, "# First draft")

    rejected = session.review_plan(approved=False, feedback="Add tests")
    session.plans.write(rejected.slug, "# Revised draft\n\nAdd tests")

    assert session.latest_plan().status == "rejected"
    assert "Add tests" in session.context_injections()[0]["content"]


def test_task_reminder_is_periodic_not_per_model_build(tmp_path: Path) -> None:
    session = runtime(tmp_path)
    task = session.tasks.create(subject="Build storage", active_form="Building storage")

    first = session.context_injections()
    second = session.context_injections()
    for index in range(10):
        session.append_message({"role": "assistant", "content": f"turn {index}"})
    third = session.context_injections()

    reminders = [entry for entry in session.reader.read_all() if entry.type == "task_reminder"]
    assert "Build storage" in first[-1]["content"]
    assert second[-1]["content"] == first[-1]["content"]
    assert "Build storage" in third[-1]["content"]
    assert len(reminders) == 2
    session.tasks.update(task.id, status="completed")
    assert session.tasks.reminder() == []


def test_apply_transaction_undo_uses_content_addressed_backup(tmp_path: Path) -> None:
    session = runtime(tmp_path)
    target = session.cwd / "hello.txt"
    target.write_text("after", encoding="utf-8")
    transaction_id = session.record_apply_transaction(
        "apply",
        [
            ApplyTransactionFile(
                path="hello.txt",
                before_exists=True,
                before_content="before",
                before_hash=hashlib.sha256(b"before").hexdigest(),
                after_exists=True,
                after_hash=hashlib.sha256(b"after").hexdigest(),
            )
        ],
    )

    session.undo_apply_transaction(transaction_id)

    assert target.read_text(encoding="utf-8") == "before"
    assert session.get_apply_transaction(transaction_id).status == "undone"
    assert any(entry.type == "transaction_event" for entry in session.reader.read_all())
    transaction = session.transactions.get(transaction_id)
    assert transaction.originating_entry_id


def test_run_diff_summaries_are_lazy_grouped_and_exclude_undone_transactions(tmp_path: Path) -> None:
    session = runtime(tmp_path)
    session.append_runtime_event(AgentEvent("run_started", "run-new", {"user_text": "Update the renderer and tests"}))
    session.append_runtime_event(AgentEvent("run_started", "run-old", {"user_text": "Old change"}))
    first = session.transactions.record(
        "write",
        [{"path": "app.py", "before_exists": False, "after_exists": True, "after_content": "first = 1\n"}],
        run_id="run-new",
    )
    session.transactions.record(
        "edit",
        [{"path": "app.py", "before_exists": True, "before_content": "first = 1\n", "after_exists": True, "after_content": "second = 2\n"}],
        run_id="run-new",
    )
    undone = session.transactions.record(
        "write",
        [{"path": "old.py", "before_exists": False, "after_exists": True, "after_content": "old = 1\n"}],
        run_id="run-old",
    )
    session.transactions.set_status(undone.transaction_id, "undone")

    summaries = session.list_run_diff_summaries()

    assert len(summaries) == 1
    assert summaries[0].run_id == "run-new"
    assert summaries[0].prompt == "Update the renderer and tests"
    assert summaries[0].changed_files == 1
    # Metadata-only listing does not need to read the first transaction's
    # artifact until the selected T1 source is opened.
    assert first.transaction_id in summaries[0].transaction_ids
    review = session.run_diff("run-new")
    assert review is not None
    assert review["files"][0]["hunks"][0]["lines"][-1]["text"] == "second = 2"


def test_subagent_metadata_persists_lifecycle_state(tmp_path: Path) -> None:
    session = runtime(tmp_path)
    session.upsert_agent_record(
        AgentRunRecord(agent_id="agent-1", agent_name="explore", task="inspect", status=AgentWorkerStatus.RUNNING)
    )

    assert session.get_agent("agent-1").status == AgentWorkerStatus.RUNNING
    assert session.subagents.meta_path("agent-1").exists()


def test_resume_marks_stale_subagent_interrupted(tmp_path: Path) -> None:
    session = runtime(tmp_path)
    session.upsert_agent_record(
        AgentRunRecord(agent_id="agent-1", agent_name="explore", task="inspect", status=AgentWorkerStatus.RUNNING)
    )
    session_id = session.session_id
    session.close()

    restored = runtime(tmp_path, session_id)

    assert restored.get_agent("agent-1").status == AgentWorkerStatus.INTERRUPTED
    assert any(
        entry.type == "subagent_event" and entry.payload.get("event") == "interrupted"
        for entry in restored.reader.read_all()
    )


def test_resume_marks_stale_shell_job_interrupted_without_pid_reconnect(tmp_path: Path) -> None:
    session = runtime(tmp_path)
    job_id = "bash-stale"
    job_dir = session.shell_jobs.root / job_id
    job_dir.mkdir()
    output_path = job_dir / "output.log"
    output_path.write_text("partial", encoding="utf-8")
    session.shell_jobs._save(
        ShellJobRecord(
            job_id=job_id,
            command="sleep 10",
            cwd=str(session.cwd),
            status="running",
            pid=999_999,
            started_at="2026-01-01T00:00:00+00:00",
            output_path=str(output_path),
        )
    )
    session_id = session.session_id
    session.close()

    restored = runtime(tmp_path, session_id)

    record = restored.shell_jobs.read(job_id)
    assert record.status == "interrupted"
    assert any(
        entry.type == "shell_job_interrupted" and entry.payload.get("job_id") == job_id
        for entry in restored.reader.read_all()
    )
    restored.close()


def test_resume_records_unfinished_tool_use_as_interrupted(tmp_path: Path) -> None:
    session = runtime(tmp_path)
    session.append_message(
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "call-1", "type": "function", "function": {"name": "write_file", "arguments": "{}"}}],
        }
    )
    session_id = session.session_id
    session.close()

    restored = runtime(tmp_path, session_id)
    tool_results = [message for message in restored.messages() if message.get("role") == "tool"]

    assert tool_results[-1]["tool_call_id"] == "call-1"
    assert tool_results[-1]["metadata"]["source"] == "interrupted_tool_use"


def test_tool_result_artifact_is_addressed_by_sha256(tmp_path: Path) -> None:
    session = runtime(tmp_path)
    metadata = session.write_tool_result_artifact(tool_call_id="call-1", tool_name="read_file", content="large result")
    digest = metadata["artifact_ref"].split("/", 1)[1]

    assert session.artifacts.read(digest) == b"large result"
    assert metadata["artifact_ref"] == f"artifacts/{digest}"

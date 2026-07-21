from __future__ import annotations

import hashlib
import json
from pathlib import Path

from agentlab.core.models import AgentEvent, AgentRunRecord, AgentWorkerMode, AgentWorkerStatus
from agentlab.session import SESSION_SCHEMA_VERSION, ApplyTransactionFile, SessionStore


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_session_jsonl_roundtrip(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    store.append("message", {"role": "user", "content": "hello"})
    store.append("message", {"role": "assistant", "content": "hi"})

    restored = SessionStore(tmp_path, store.session_id)
    assert [message["content"] for message in restored.messages()] == ["hello", "hi"]
    assert store.session_id in SessionStore.list_sessions(tmp_path)
    assert store.path == store.session_dir / "transcript.jsonl"
    assert store.path.exists()
    assert store.agents_dir.exists()
    assert store.tool_results_dir.exists()


def test_session_manifest_marks_v2_and_legacy_sessions(tmp_path: Path) -> None:
    current = SessionStore(tmp_path)
    current.append_message({"role": "user", "content": "current"})

    legacy_dir = current.root / "legacy-session"
    legacy_dir.mkdir()
    (legacy_dir / "transcript.jsonl").write_text(
        json.dumps(
            {
                "type": "message",
                "payload": {"role": "user", "content": "legacy"},
                "created_at": "2026-01-01T00:00:00+00:00",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    restored = SessionStore(tmp_path, current.session_id)
    legacy = SessionStore(tmp_path, "legacy-session")
    summaries = {item.session_id: item for item in SessionStore.list_session_summaries(tmp_path)}

    assert restored.schema_version == SESSION_SCHEMA_VERSION
    assert not restored.is_legacy
    assert legacy.schema_version == 0
    assert legacy.is_legacy
    assert summaries[current.session_id].schema_version == SESSION_SCHEMA_VERSION
    assert summaries["legacy-session"].schema_version == 0


def test_session_with_legacy_join_group_cannot_resume(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    store.upsert_agent_record(
        AgentRunRecord(
            agent_id="agent-1",
            agent_name="explore",
            task="legacy fan-in",
            join_group_id="group-1",
        )
    )

    restored = SessionStore(tmp_path, store.session_id)
    summaries = {item.session_id: item for item in SessionStore.list_session_summaries(tmp_path)}

    assert restored.schema_version == SESSION_SCHEMA_VERSION
    assert restored.is_legacy
    assert summaries[store.session_id].is_legacy


def test_current_agent_records_do_not_write_retired_join_group_field(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    store.upsert_agent_record(AgentRunRecord(agent_id="agent-1", agent_name="explore", task="current"))

    snapshot = json.loads(store.agents_path.read_text(encoding="utf-8"))

    assert "join_group_id" not in snapshot["agents"]["agent-1"]


def test_pending_steers_follow_append_only_queue_and_drain_order(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    first = store.append_steer_event({"run_id": "run-1", "display_text": "first", "model_text": "FIRST"})
    second = store.append_steer_event({"run_id": "run-1", "display_text": "second", "model_text": "SECOND"})

    pending = store.pending_steers()
    assert [item["display_text"] for item in pending] == ["first", "second"]

    store.append_steer_event({**first.payload, "status": "drained"})
    assert [item["steer_id"] for item in store.pending_steers()] == [second.payload["steer_id"]]


def test_agent_snapshot_roundtrip_and_update(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    record = store.upsert_agent_record(
        AgentRunRecord(
            agent_id="agent-1",
            agent_name="explore",
            task="inspect auth",
            status=AgentWorkerStatus.RUNNING,
            mode=AgentWorkerMode.BACKGROUND,
            transcript_ref="agents/agent-1/transcript.jsonl",
        )
    )

    assert record.started_at
    restored = SessionStore(tmp_path, store.session_id)
    assert restored.get_agent("agent-1") is not None
    assert restored.latest_agents()[0].status == AgentWorkerStatus.RUNNING

    updated = restored.update_agent_record("agent-1", status="completed", result_ref="agents/agent-1/result.json")

    assert updated is not None
    assert updated.status == AgentWorkerStatus.COMPLETED
    assert updated.completed_at
    assert updated.result_ref == "agents/agent-1/result.json"
    events = [event for event in restored.load() if event.type == "agent_event"]
    assert len(events) == 2


def test_agent_record_can_resume_same_agent_id(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    completed = store.upsert_agent_record(
        {
            "agent_id": "agent-1",
            "agent_name": "explore",
            "task": "inspect auth",
            "status": "completed",
            "mode": "background",
            "result_ref": "agents/agent-1/result.json",
            "transcript_ref": "agents/agent-1/transcript.jsonl",
        }
    )

    resumed = store.upsert_agent_record(
        {
            "agent_id": "agent-1",
            "agent_name": "explore",
            "task": "inspect auth",
            "status": "running",
            "mode": "background",
            "result_ref": "agents/agent-1/result.json",
            "transcript_ref": "agents/agent-1/transcript.jsonl",
        }
    )

    assert completed.completed_at
    assert resumed.agent_id == "agent-1"
    assert resumed.status == AgentWorkerStatus.RUNNING
    assert resumed.completed_at == ""
    assert [record.agent_id for record in store.latest_agents()] == ["agent-1"]


def test_mark_active_agents_paused(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    store.upsert_agent_record({"agent_id": "running", "agent_name": "explore", "task": "run", "status": "running", "mode": "background"})
    store.upsert_agent_record({"agent_id": "waiting", "agent_name": "explore", "task": "wait", "status": "waiting_permission", "mode": "background"})
    store.upsert_agent_record({"agent_id": "done", "agent_name": "explore", "task": "done", "status": "completed", "mode": "background"})

    paused = store.mark_active_agents_paused()

    assert {item.agent_id for item in paused} == {"running", "waiting"}
    statuses = {item.agent_id: item.status for item in store.latest_agents()}
    assert statuses["running"] == AgentWorkerStatus.PAUSED
    assert statuses["waiting"] == AgentWorkerStatus.PAUSED
    assert statuses["done"] == AgentWorkerStatus.COMPLETED


def test_legacy_flat_session_jsonl_is_ignored(tmp_path: Path) -> None:
    root = tmp_path / ".agentlab" / "sessions"
    root.mkdir(parents=True)
    (root / "legacy.jsonl").write_text("", encoding="utf-8")

    assert SessionStore.list_sessions(tmp_path) == []


def test_session_summary_uses_title_then_user_fallback(tmp_path: Path) -> None:
    first = SessionStore(tmp_path)
    first.append_message({"role": "user", "content": "explain the command system"})

    second = SessionStore(tmp_path)
    second.append_message({"role": "user", "content": "old title source"})
    second.set_title("Slash command work")

    summaries = {summary.session_id: summary for summary in SessionStore.list_session_summaries(tmp_path)}

    assert summaries[first.session_id].title == "explain the command system"
    assert summaries[second.session_id].title == "Slash command work"
    assert summaries[second.session_id].event_count == 2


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
    store.append_runtime_event(AgentEvent(event="run_started", run_id="r1"))
    store.append("message", {"role": "user", "content": "one"})
    store.append("message", {"role": "assistant", "content": "two"})
    store.rewind_conversation(1)
    events = store.load()
    assert any(event.type == "runtime_event" for event in events)
    assert [event.payload["content"] for event in events if event.type == "message"] == ["one"]


def test_apply_transaction_roundtrip_and_undo(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    target = tmp_path / "hello.txt"
    target.write_text("before", encoding="utf-8")
    tx_id = store.record_apply_transaction(
        "run:test",
        [
            ApplyTransactionFile(
                path="hello.txt",
                before_exists=True,
                before_content="before",
                before_hash="dummynotused",
                after_exists=True,
                after_content="after",
                after_hash=_hash_text("after"),
            )
        ],
    )
    target.write_text("after", encoding="utf-8")

    restored = SessionStore(tmp_path, store.session_id)
    assert restored.latest_apply_transaction().transaction_id == tx_id
    restored.undo_apply_transaction(tx_id)
    assert target.read_text(encoding="utf-8") == "before"
    assert any(event.type == "undo" for event in restored.load())


def test_apply_transaction_undo_refuses_after_hash_mismatch(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    target = tmp_path / "hello.txt"
    tx_id = store.record_apply_transaction(
        "run:test",
        [
            ApplyTransactionFile(
                path="hello.txt",
                before_exists=False,
                after_exists=True,
                after_content="after",
                after_hash=_hash_text("after"),
            )
        ],
    )
    target.write_text("changed later", encoding="utf-8")

    try:
        store.undo_apply_transaction(tx_id)
    except RuntimeError as exc:
        assert "file changed after apply" in str(exc)
    else:
        raise AssertionError("undo should fail when current content no longer matches transaction after hash")
    assert target.read_text(encoding="utf-8") == "changed later"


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


def test_compaction_keeps_messages_appended_after_boundary(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    first = store.append_message({"role": "user", "content": "old request"}).payload["id"]
    second = store.append_message({"role": "assistant", "content": "recent answer"}).payload["id"]
    store.append_compaction(
        {
            "summary": "old request was handled",
            "source_message_ids": [first],
            "retained_message_ids": [second],
        }
    )
    store.append_message({"role": "tool", "tool_call_id": "call-after", "name": "read_file", "content": "new tool result"})

    assert [message["content"] for message in store.active_messages_after_compaction()] == ["recent answer", "new tool result"]


def test_repeated_compaction_does_not_resurrect_older_source_messages(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    first = store.append_message({"role": "user", "content": "ancient request"}).payload["id"]
    second = store.append_message({"role": "assistant", "content": "first retained"}).payload["id"]
    store.append_compaction(
        {
            "summary": "ancient request summarized",
            "source_message_ids": [first],
            "retained_message_ids": [second],
        }
    )
    third = store.append_message({"role": "user", "content": "new middle request"}).payload["id"]
    fourth = store.append_message({"role": "assistant", "content": "latest retained"}).payload["id"]
    store.append_compaction(
        {
            "summary": "combined summary",
            "source_message_ids": [third],
            "retained_message_ids": [fourth],
        }
    )

    assert [message["content"] for message in store.active_messages_after_compaction()] == ["latest retained"]


def test_compaction_expanded_payload_roundtrip(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    store.append_compaction(
        {
            "strategy": "local",
            "summary": "short summary",
            "summary_markdown": "## Goal\n- keep going",
            "recent_tail": "[user] latest",
            "trigger_reason": "auto",
            "phase": "post_tool",
            "before_tokens": 140_000,
            "after_tokens": 40_000,
            "active_tokens_before": 140_000,
            "active_tokens_after": 40_000,
            "model_context_window_tokens": 200_000,
            "target_tokens": 40_000,
            "compaction_usage": {"input_tokens": 1200, "output_tokens": 300},
            "quality_warnings": ["large retained tail"],
        }
    )

    compaction = SessionStore(tmp_path, store.session_id).latest_compaction()
    assert compaction is not None
    assert compaction.summary_markdown == "## Goal\n- keep going"
    assert compaction.recent_tail == "[user] latest"
    assert compaction.trigger_reason == "auto"
    assert compaction.phase == "post_tool"
    assert compaction.model_context_window_tokens == 200_000
    assert compaction.target_tokens == 40_000
    assert compaction.compaction_usage["input_tokens"] == 1200
    assert compaction.quality_warnings == ["large retained tail"]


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
    store.append_task_event(
        {
            "schema_version": 2,
            "id": "task-1",
            "subject": "Inspect",
            "status": "ready",
            "owner": "main",
            "execution_hint": "subagent_readonly",
            "workspace_scope": ["agentlab/session.py"],
            "parallel_group": "research",
        }
    )
    store.append_task_event({"schema_version": 2, "id": "task-1", "subject": "Inspect", "status": "completed", "owner": "main", "evidence": [{"summary": "done"}]})
    store.append_task_event({"schema_version": 2, "id": "task-2", "subject": "Review", "status": "cancelled", "owner": "explore:one"})

    restored = SessionStore(tmp_path, store.session_id)
    tasks = restored.latest_tasks()

    assert [task.id for task in tasks] == ["task-1", "task-2"]
    assert tasks[0].status.value == "completed"
    assert tasks[0].execution_hint.value == "subagent_readonly"
    assert tasks[0].workspace_scope == ["agentlab/session.py"]
    assert tasks[0].parallel_group == "research"
    assert tasks[1].owner == "explore:one"
    snapshot = json.loads(store.tasks_path.read_text(encoding="utf-8"))
    assert snapshot["order"] == ["task-1", "task-2"]
    assert snapshot["tasks"]["task-1"]["status"] == "completed"
    assert snapshot["tasks"]["task-1"]["execution_hint"] == "subagent_readonly"


def test_missing_task_snapshot_rebuilds_from_transcript(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    store.append_task_event({"schema_version": 2, "id": "task-1", "subject": "Inspect", "status": "ready", "owner": "main"})
    store.tasks_path.unlink()

    restored = SessionStore(tmp_path, store.session_id)
    tasks = restored.latest_tasks()

    assert [task.id for task in tasks] == ["task-1"]
    assert restored.tasks_path.exists()


def test_plan_events_write_snapshot_and_markdown(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    store.append_plan_event(
        {
            "plan_id": "plan-1",
            "run_id": "run-1",
            "prompt": "plan it",
            "title": "Plan",
            "markdown": "Do it",
            "status": "approved",
        }
    )

    restored = SessionStore(tmp_path, store.session_id)
    plan = restored.latest_approved_plan()

    assert plan is not None
    assert plan.plan_id == "plan-1"
    assert plan.file_path == "plans/plan-1.md"
    assert (restored.session_dir / plan.file_path).read_text(encoding="utf-8") == "Do it"
    snapshot = json.loads(restored.plans_path.read_text(encoding="utf-8"))
    assert snapshot["active_plan_id"] == "plan-1"
    assert snapshot["plans"]["plan-1"]["file_hash"] == _hash_text("Do it")


def test_missing_plan_snapshot_rebuilds_from_transcript(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    store.append_plan_event(
        {
            "plan_id": "plan-1",
            "run_id": "run-1",
            "prompt": "plan it",
            "title": "Plan",
            "markdown": "Do it",
            "status": "proposed",
        }
    )
    store.plans_path.unlink()

    restored = SessionStore(tmp_path, store.session_id)
    plans = restored.latest_plans()

    assert [plan.plan_id for plan in plans] == ["plan-1"]
    assert restored.plans_path.exists()


def test_plan_markdown_user_edit_syncs_to_plan_event(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    store.append_plan_event(
        {
            "plan_id": "plan-1",
            "run_id": "run-1",
            "prompt": "plan it",
            "title": "Plan",
            "markdown": "Do it",
            "status": "approved",
        }
    )
    plan = store.latest_approved_plan()
    assert plan is not None
    (store.session_dir / plan.file_path).write_text("Do it better", encoding="utf-8")

    synced = store.sync_plan_files()
    updated = store.latest_approved_plan()

    assert synced[-1].markdown == "Do it better"
    assert updated is not None
    assert updated.source == "user_edit"
    assert updated.file_hash == _hash_text("Do it better")
    plan_events = [event for event in store.load() if event.type == "plan_event"]
    assert plan_events[-1].payload["source"] == "user_edit"


def test_legacy_task_events_are_ignored_by_v2_snapshot(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    store.append_task_event({"id": "legacy", "subject": "Old task", "status": "pending"})

    restored = SessionStore(tmp_path, store.session_id)

    assert restored.latest_tasks() == []


def test_large_tool_result_spills_to_session_tool_results(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    large = "status=ok\n" + "x" * 40_000

    event = store.append_message({"role": "tool", "tool_call_id": "call/1", "name": "read_file", "content": large})
    message = event.payload

    assert message["content"].startswith("status=ok")
    assert "tool_result_spilled=" in message["content"]
    assert "read_artifact" in message["content"]
    assert message["metadata"]["tool_result_spilled"] is True
    spilled = store.session_dir / message["metadata"]["tool_result_path"]
    assert spilled.exists()
    assert spilled.read_text(encoding="utf-8") == large

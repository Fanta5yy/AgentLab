from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path

import pytest

from agentlab.runtime import AgentLabRuntime, PromptSubmission, RuntimeBusyError
from agentlab.security.models import PermissionWriteGrant
from tests.conftest import FakeProvider, FakeTurn


@pytest.mark.parametrize("resume", [True, False])
async def test_session_change_resets_transient_grants_and_binds_jobs(tmp_path: Path, resume: bool):
    events = []

    async def collect(kind, payload):
        events.append(kind)

    runtime = AgentLabRuntime(cwd=tmp_path, provider=FakeProvider([]), event_sink=collect)
    try:
        first = runtime.session_id
        runtime.store.append("shell_domain_decision", {"host": "first.test", "decision": "session_allow"})
        if resume:
            await runtime.start_new_session()
        config = runtime.run_config
        config.permission_context = replace(
            config.permission_context,
            external_write_grants=(PermissionWriteGrant(path=tmp_path.parent / "external"),),
        )
        config.shell_session_allowed_domains.add("previous.test")
        config.web_fetch_session_allowed_domains.add("previous.test")
        config.shell_session_allowed_local_ports.add(4444)
        config.shell_call_allowed_domains["old"] = {"previous.test"}
        if resume:
            await runtime.switch_session(first)
        else:
            await runtime.start_new_session()
        assert runtime.run_config.shell_session_allowed_domains == ({"first.test"} if resume else set())
        assert runtime.run_config.permission_context.external_write_grants == ()
        assert not runtime.run_config.web_fetch_session_allowed_domains
        assert not runtime.run_config.shell_session_allowed_local_ports
        assert not runtime.run_config.shell_call_allowed_domains
        await runtime.store.shell_jobs.notify("shell_job_completed", {})
        assert events[-1] == "shell_job_completed"
    finally:
        await runtime.close()


async def test_background_workers_wake_agent_without_tui(tmp_path: Path):
    runtime = AgentLabRuntime(cwd=tmp_path, provider=FakeProvider([FakeTurn(content="combined")]))
    try:
        for worker in ("one", "two", "one"):
            await runtime.ensure_agent().emit("agent_finished", {"background": True, "agent_id": worker})
        async with asyncio.timeout(2):
            while not runtime.store.messages() or runtime.busy:
                await asyncio.sleep(0.02)
        messages = runtime.store.messages()
        assert not any(m["role"] == "user" for m in messages)
        batches = [
            json.loads(m["content"])
            for m in messages
            if m.get("metadata", {}).get("source") == "background_agent_notification"
        ]
        assert len(batches) == 1
        assert [w["agent_id"] for w in batches[0]["workers"]] == ["one", "two"]
    finally:
        await runtime.close()


async def test_completed_worker_resumes_parent_without_a_terminal(tmp_path: Path):
    provider = FakeProvider([FakeTurn(content="inspected"), FakeTurn(content="combined")])
    finished = asyncio.Event()

    async def collect(event, payload):
        if event == "dispatch_finished":
            finished.set()

    runtime = AgentLabRuntime(cwd=tmp_path, provider=provider, event_sink=collect)
    try:
        worker = await runtime.start_subagent("explore", "Inspect this workspace")
        await asyncio.wait_for(finished.wait(), timeout=4)
        messages = runtime.store.messages()
        notifications = [m for m in messages if m.get("metadata", {}).get("source") == "background_agent_notification"]
        assert len(notifications) == 1
        assert json.loads(notifications[0]["content"])["workers"][0]["agent_id"] == worker.agent_id
        assert messages[-1]["content"] == "combined"
        assert not any(m["role"] == "user" for m in messages)
    finally:
        await runtime.close()


async def test_queued_input_runs_after_direct_turn_in_fifo_order(tmp_path: Path):
    started, resume, done = asyncio.Event(), asyncio.Event(), asyncio.Event()
    replies = []

    async def collect(event, _payload):
        if event == "run_started" and not started.is_set():
            started.set()
            await resume.wait()
        if event == "dispatch_finished" and len(replies) == 2:
            done.set()

    async def on_result(result):
        replies.append(result.final_text)

    provider = FakeProvider([FakeTurn(content=word) for word in ("first", "second", "third")])
    runtime = AgentLabRuntime(cwd=tmp_path, provider=provider, event_sink=collect)
    runtime.dispatch.on_result = on_result
    try:
        direct = asyncio.create_task(runtime.run_prompt("one"))
        await asyncio.wait_for(started.wait(), timeout=2)
        with pytest.raises(RuntimeBusyError):
            await runtime.run_prompt("not admitted")
        for text in ("two", "three"):
            assert await runtime.submit(PromptSubmission(text, text)) == "queued"
        resume.set()
        assert (await direct).final_text == "first"
        await asyncio.wait_for(done.wait(), timeout=3)
        assert replies == ["second", "third"]
        assert [m["content"] for m in runtime.store.messages() if m["role"] == "user"] == ["one", "two", "three"]
    finally:
        await runtime.close()


async def test_close_drains_direct_run_and_drops_queued_input(tmp_path: Path):
    started = asyncio.Event()

    async def collect(event, _payload):
        if event == "model_context_prepared":
            started.set()
            await asyncio.Event().wait()

    provider = FakeProvider([])
    runtime = AgentLabRuntime(cwd=tmp_path, provider=provider, event_sink=collect)
    direct = asyncio.create_task(runtime.run_prompt("first"))
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        assert await runtime.submit(PromptSubmission("second", "second")) == "queued"
        await asyncio.wait_for(runtime.close(), timeout=2)
        with pytest.raises(asyncio.CancelledError):
            await direct
        assert not runtime.busy and not runtime.dispatch.queue.items
        assert not provider.requests
        with pytest.raises(RuntimeError, match="closed"):
            await runtime.submit(PromptSubmission("late", "late"))
    finally:
        await runtime.close()


async def test_switch_before_provider_initialization_is_lazy(tmp_path: Path, monkeypatch):
    runtime = AgentLabRuntime(cwd=tmp_path)
    try:
        monkeypatch.setattr(runtime, "ensure_agent", lambda: pytest.fail("unexpected model initialization"))
        first = runtime.session_id
        await runtime.start_new_session()
        await runtime.switch_session(first)
        assert runtime.session_id == first
    finally:
        await runtime.close()


async def test_failed_start_callback_releases_the_run_scope(tmp_path: Path):
    async def fail_on_start(event, _payload):
        if event == "run_started":
            raise RuntimeError("event consumer disconnected")

    runtime = AgentLabRuntime(cwd=tmp_path, provider=FakeProvider([]), event_sink=fail_on_start)
    try:
        with pytest.raises(RuntimeError, match="disconnected"):
            await runtime.run_prompt("inspect", tool_allowlist=("Read",))
        assert not runtime.busy
        assert runtime.active_run_id == ""
        assert runtime.run_config.tool_allowlist == ()
        assert not runtime.request_steer("too late")
    finally:
        await runtime.close()


async def test_standalone_continues_goal_and_starts_scheduler(tmp_path: Path):
    provider = FakeProvider([
        FakeTurn(content="first"), FakeTurn(content="not_yet\nmissing check"),
        FakeTurn(content="verified"), FakeTurn(content="met\nverified"),
    ])
    runtime = AgentLabRuntime(cwd=tmp_path, provider=provider)
    try:
        runtime.set_goal("verify the change")
        result = await runtime.run_prompt("start")
        assert result.final_text == "verified"
        assert len(result.run_ids) == 2
        assert runtime.store.current_goal().evaluated_turns == 2
        assert runtime.task_scheduler.running
    finally:
        await runtime.close()
    assert not runtime.task_scheduler.running

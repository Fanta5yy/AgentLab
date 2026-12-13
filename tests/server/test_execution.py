import asyncio

import pytest

from agentlab.core.models import StopReason
from agentlab.providers.base import ProviderEvent, ToolCall
from agentlab.session.session import SessionRuntime
from agentlab_server.decisions import DecisionResponse, DecisionPrompt
from agentlab_server.events import EventsExpired, TextDelta, ToolUpdate
from agentlab_server.execution import ExecutionConfig, ExecutionHost, open_session, _STATUS
from agentlab_server.turns import TurnBusyError, TurnRequest, TurnStatus
from tests.conftest import FakeProvider, FakeTurn


async def collect(handle):
    async with asyncio.timeout(5):
        return [event async for event in handle.events()]


async def test_multiple_turns_ownership_recovery_and_lock(tmp_path):
    config = ExecutionConfig(tmp_path)
    provider = FakeProvider([FakeTurn(content="first"), FakeTurn(content="second")])
    async with open_session(config, provider=provider) as session:
        sid = session.session_id
        first = await session.start_turn(TurnRequest("one", model_text="model one", source_message_id="msg1"))
        with pytest.raises(TurnBusyError):
            await session.start_turn(TurnRequest("busy"))
        with pytest.raises(TurnBusyError):
            async with open_session(config, resume_session=sid, provider=provider):
                pytest.fail("Session writer must be exclusive")
        events = await collect(first)
        result = await first.wait()
        assert result == await first.wait()
        assert result.status == TurnStatus.COMPLETED
        assert result.final_text == "first" and result.turn_id == first.id
        assert result.usage.model_calls == 1
        assert [e.sequence for e in events] == list(range(1, len(events) + 1))
        assert all(e.turn_id == first.id and e.session_id == sid for e in events)
        assert events[0].kind == "turn.started" and events[-1].kind == "turn.completed"
        assert "".join(e.payload.delta for e in events if isinstance(e.payload, TextDelta)) == "first"
        second = await session.start_turn(TurnRequest("two"))
        await first.cancel()
        assert (await second.wait()).final_text == "second"
        assert second.id != first.id and not session.busy
        assert len(provider.requests) == 2
        await asyncio.gather(session.close(), session.close())
        with pytest.raises(RuntimeError, match="closed"):
            await session.start_turn(TurnRequest("late"))
    async with open_session(config, resume_session=sid, provider=provider) as resumed:
        assert resumed.session_id == sid and len(provider.requests) == 2
        assert (await (await resumed.start_turn(TurnRequest("three"))).wait()).status == TurnStatus.COMPLETED
        messages = provider.requests[-1]["messages"]
        assert [m["content"] for m in messages if m["role"] == "user"] == ["model one", "two", "three"]
    store = SessionRuntime(tmp_path, sid, hosted=True)
    try:
        meta = next(m["metadata"] for m in store.messages() if m["role"] == "user")
        assert meta["source_message_id"] == "msg1" and meta["turn_id"] == first.id
    finally:
        store.close()


async def test_workspace_binding_and_no_terminal_takeover(tmp_path):
    config = ExecutionConfig(tmp_path)
    terminal = SessionRuntime(tmp_path)
    terminal.close()
    host = ExecutionHost()
    with pytest.raises(FileNotFoundError):
        async with host.open_session(config, resume_session=terminal.session_id):
            pytest.fail()
    with pytest.raises(RuntimeError, match="caller stopped"):
        async with host.open_session(config, provider=FakeProvider([])) as session:
            sid = session.session_id
            raise RuntimeError("caller stopped")
    async with host.open_session(config, resume_session=sid, provider=FakeProvider([])):
        pass
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(PermissionError):
        async with host.open_session(ExecutionConfig(other)):
            pytest.fail()
    await host.close()


class HangingProvider(FakeProvider):
    def __init__(self):
        super().__init__([])
        self.started = asyncio.Event()

    async def stream(self, *args, **kwargs):
        if not self.started.is_set():
            yield ProviderEvent("content_delta", content="partial")
            self.started.set()
            await asyncio.Event().wait()
        yield ProviderEvent("message_done", content="next")


async def test_stop_before_start_and_during_stream_cancelled_waiter(tmp_path):
    provider = HangingProvider()
    async with open_session(ExecutionConfig(tmp_path), provider=provider) as session:
        early = await session.start_turn(TurnRequest("stop before start"))
        await early.cancel()
        assert not provider.started.is_set()
        assert [e.kind for e in await collect(early)].count("turn.cancelled") == 1
        handle = await session.start_turn(TurnRequest("stream"))
        await asyncio.wait_for(provider.started.wait(), 3)
        waiter = asyncio.create_task(handle.wait())
        await asyncio.sleep(0)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        assert session.busy and not handle.done
        await asyncio.wait_for(asyncio.gather(handle.cancel(), handle.cancel()), 3)
        result = await handle.wait()
        assert result.status == TurnStatus.CANCELLED and result.run_ids
        assert [e.kind for e in await collect(handle)].count("turn.cancelled") == 1
        next_turn = await session.start_turn(TurnRequest("next"))
        await handle.cancel()
        assert (await next_turn.wait()).status == TurnStatus.COMPLETED
    store = SessionRuntime(tmp_path, session.session_id, hosted=True)
    try:
        assert any(m["content"] == "partial" and m["metadata"]["partial"] for m in store.messages())
    finally:
        store.close()


async def test_failed_turn_does_not_expose_error_or_block_next(tmp_path):
    provider = FakeProvider([FakeTurn(content="broken"), FakeTurn(content="ok")], fail_after_delta=True)
    async with open_session(ExecutionConfig(tmp_path), provider=provider) as session:
        first = await session.start_turn(TurnRequest("one"))
        result = await first.wait()
        assert result.status == TurnStatus.FAILED and not result.final_text
        assert "stream failed" not in repr((result, await collect(first)))
        provider.fail_after_delta = False
        assert (await (await session.start_turn(TurnRequest("two"))).wait()).final_text == "ok"


async def test_slow_consumer_cannot_block_execution(tmp_path, monkeypatch):
    class Burst(FakeProvider):
        async def stream(self, *args, **kwargs):
            for i in range(300):
                yield ProviderEvent("content_delta", content="a")
            yield ProviderEvent("message_done", content="a" * 300)

    async with open_session(ExecutionConfig(tmp_path), provider=Burst([])) as session:
        handle = await session.start_turn(TurnRequest("long"))
        assert (await asyncio.wait_for(handle.wait(), 5)).status == TurnStatus.COMPLETED
        assert [e.payload.delta for e in await collect(handle) if e.kind == "content.delta"] == ["a" * 300]
        from agentlab_server.events import TurnStream
        monkeypatch.setattr("agentlab_server.turns.TurnStream", lambda *args: TurnStream(*args, capacity=2))
        slow = await session.start_turn(TurnRequest("expired"))
        assert (await asyncio.wait_for(slow.wait(), 5)).status == TurnStatus.COMPLETED
        with pytest.raises(EventsExpired):
            await collect(slow)


def test_every_stop_reason_has_a_result():
    assert set(_STATUS) == set(StopReason)
    assert _STATUS[StopReason.PROVIDER_RETRY_EXHAUSTED] == TurnStatus.PAUSED
    assert _STATUS[StopReason.BLOCKED] == TurnStatus.BLOCKED
    assert _STATUS[StopReason.NEEDS_INPUT] == TurnStatus.NEEDS_INPUT


def write_provider(target):
    return FakeProvider([
        FakeTurn(tool_calls=[ToolCall("write", "Write", {"file_path": str(target), "content": "{}"})]),
        FakeTurn(content="done"),
    ])


@pytest.mark.parametrize("action", ["approve", "deny", "changed", "cancel", "timeout", "unattended"])
async def test_approval_is_scoped_to_turn_and_file_version(tmp_path, action):
    target = tmp_path / ".agentlab" / "settings.json"
    target.parent.mkdir()
    timeout = {"timeout": 0.05, "unattended": None}.get(action, 3)
    provider = write_provider(target)
    async with open_session(ExecutionConfig(tmp_path, timeout), provider=provider) as session:
        handle = await session.start_turn(TurnRequest("write"))
        events = []
        approval = DecisionResponse(action="approve")
        async with asyncio.timeout(5):
            async for event in handle.events():
                events.append(event)
                if event.kind == "decision.requested":
                    prompt = event.payload
                    assert isinstance(prompt, DecisionPrompt) and prompt.tool == "Write"
                    assert prompt.preview == "{}" and prompt.target == str(target)
                    if action in {"timeout", "unattended"}:
                        continue
                    assert handle.pending_decision == prompt and handle.status == TurnStatus.WAITING_DECISION
                    assert not await handle.respond("old", approval)
                    assert not await handle.respond(prompt.id, DecisionResponse(action="answer", answers=("yes",)))
                    if action == "cancel":
                        await handle.cancel()
                    else:
                        if action == "changed":
                            target.write_text("external")
                        response = DecisionResponse(action="deny") if action == "deny" else approval
                        assert await handle.respond(prompt.id, response)
                    assert not await handle.respond(prompt.id, approval)
        result = await handle.wait()
        assert handle.pending_decision is None
        prompts = [e.payload for e in events if e.kind == "decision.requested"]
        assert len(prompts) == (0 if action == "unattended" else 1)
        assert sum(e.kind == "decision.resolved" for e in events) == len(prompts)
        if action == "approve":
            assert target.read_text() == "{}"
            assert [e.kind for e in events if isinstance(e.payload, ToolUpdate)] == [
                "tool.requested", "tool.started", "tool.finished"
            ]
        elif action == "changed":
            assert target.read_text() == "external"
            assert any(e.kind == "tool.finished" and e.payload.status != "ok" for e in events)
        else:
            assert not target.exists() and all(e.kind != "tool.started" for e in events)
        if action == "cancel":
            assert result.status == TurnStatus.CANCELLED
        for prompt in prompts:
            assert not await handle.respond(prompt.id, approval)


async def test_second_turn_question_and_delayed_response(tmp_path):
    def question(task):
        return FakeTurn(tool_calls=[ToolCall(task, "AskUserQuestion", {
            "questions": [{"question": "Choose", "options": [{"label": "A"}, {"label": "B"}]}]
        })])
    provider = FakeProvider([question("first"), FakeTurn(content="one"), question("second"), FakeTurn(content="two")])
    async with open_session(ExecutionConfig(tmp_path, 3), provider=provider) as session:
        old = None
        answer = DecisionResponse(action="answer", answers=("B",))
        for expected in ("one", "two"):
            handle = await session.start_turn(TurnRequest("ask"))
            async for event in handle.events():
                if event.kind == "decision.requested":
                    prompt = event.payload
                    assert prompt.questions[0].options == ("A", "B")
                    if old:
                        assert not await old.respond(prompt.id, answer)
                    assert not await handle.respond(prompt.id, DecisionResponse(action="approve"))
                    assert await handle.respond(prompt.id, answer)
            assert (await handle.wait()).final_text == expected
            assert any(m["role"] == "tool" and "B" in m["content"] for m in provider.requests[-1]["messages"])
            old = handle


async def test_cancelled_decision_reconciles_tool_before_next_input(tmp_path):
    target = tmp_path / ".agentlab" / "settings.json"
    target.parent.mkdir()
    provider = write_provider(target)
    async with open_session(ExecutionConfig(tmp_path, 3), provider=provider) as session:
        handle = await session.start_turn(TurnRequest("write"))
        async for event in handle.events():
            if event.kind == "decision.requested":
                await handle.cancel()
        later = await session.start_turn(TurnRequest("continue"))
        assert (await later.wait()).status == TurnStatus.COMPLETED
        messages = provider.requests[-1]["messages"]
        assert len([m for m in messages if m.get("tool_call_id") == "write"]) == 1
        assert not target.exists()


async def test_startup_failure_has_one_terminal_and_no_internal_details(tmp_path, monkeypatch):
    def fail(_):
        raise RuntimeError("private bootstrap diagnostics")
    monkeypatch.setattr("agentlab.runtime.engine.AgentLabRuntime.ensure_agent", fail)
    async with open_session(ExecutionConfig(tmp_path), provider=FakeProvider([])) as session:
        handle = await session.start_turn(TurnRequest("start"))
        result = await handle.wait()
        assert result.status == TurnStatus.FAILED and not result.run_ids
        events = await collect(handle)
        assert [e.kind for e in events].count("turn.failed") == 1
        assert "private bootstrap" not in repr((result, events))


async def test_host_shutdown_cancels_active_run_and_releases_lock(tmp_path):
    host = ExecutionHost()
    provider = HangingProvider()
    async with host.open_session(ExecutionConfig(tmp_path), provider=provider) as session:
        handle = await session.start_turn(TurnRequest("hang"))
        await asyncio.wait_for(provider.started.wait(), 3)
        await asyncio.wait_for(host.close(), 3)
        assert (await handle.wait()).status == TurnStatus.CANCELLED
        SessionRuntime(tmp_path, session.session_id, hosted=True).close()


@pytest.mark.parametrize("changed", [False, True])
async def test_plan_review_keeps_core_wrapper_on_later_turn(tmp_path, changed):
    provider = FakeProvider([
        FakeTurn(content="Ready"),
        FakeTurn(tool_calls=[ToolCall("review", "ExitPlanMode", {})]),
        FakeTurn(content="Done"),
    ])
    store = SessionRuntime(tmp_path, hosted=True)
    try:
        plan = store.enter_plan_mode()
        document = store.plans.write(plan.slug, "# Plan\n\nRead docs")
    finally:
        store.close()
    async with open_session(ExecutionConfig(tmp_path, 3), resume_session=store.session_id, provider=provider) as session:
        await (await session.start_turn(TurnRequest("hello"))).wait()
        handle = await session.start_turn(TurnRequest("review the plan"))
        async for event in handle.events():
            if event.kind == "decision.requested":
                assert event.payload.kind == "plan_review" and "Read docs" in event.payload.preview
                if changed:
                    document.path.write_text("# Different plan")
                assert await handle.respond(event.payload.id, DecisionResponse(action="approve"))
            if event.kind == "tool.finished":
                assert event.payload.status == ("error" if changed else "ok")
        assert (await handle.wait()).status == TurnStatus.COMPLETED
    restored = SessionRuntime(tmp_path, store.session_id, hosted=True)
    try:
        assert restored.latest_plan().status == ("entered" if changed else "approved")
        if changed:
            assert restored.plans.read(plan.slug).markdown == "# Different plan"
        assert any(e.event == "plan_reviewed" for e in restored.load_runtime_events())
    finally:
        restored.close()


async def test_cancel_while_tool_runs_stops_rest_of_batch(tmp_path, monkeypatch):
    from agentlab.tools.files.edit import WriteTool
    calls = []
    started = asyncio.Event()

    async def slow_write(self, args, ctx):
        calls.append(args.file_path)
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(WriteTool, "run", slow_write)
    provider = FakeProvider([FakeTurn(tool_calls=[
        ToolCall(str(i), "Write", {"file_path": str(tmp_path / f"{i}.txt"), "content": "x"})
        for i in (1, 2)
    ])])
    async with open_session(ExecutionConfig(tmp_path), provider=provider) as session:
        handle = await session.start_turn(TurnRequest("write twice"))
        await asyncio.wait_for(started.wait(), 3)
        await asyncio.wait_for(handle.cancel(), 3)
        assert (await handle.wait()).status == TurnStatus.CANCELLED
        assert calls == [str(tmp_path / "1.txt")]
        assert len(provider.requests) == 1
        assert sum(e.kind == "tool.started" for e in await collect(handle)) == 1


async def test_retry_exhaustion_pauses_without_automatic_replay(tmp_path, monkeypatch):
    monkeypatch.setattr("agentlab.core.streaming.PROVIDER_RETRY_ATTEMPTS", 3)
    monkeypatch.setattr("agentlab.core.streaming.retry_backoff_seconds", lambda *_: 0)

    class Unavailable(FakeProvider):
        async def stream(self, *args, **kwargs):
            self.requests.append(kwargs)
            if len(self.requests) <= 3:
                raise TimeoutError("private failure")
            yield ProviderEvent("message_done", content="recovered")

    provider = Unavailable([])
    async with open_session(ExecutionConfig(tmp_path), provider=provider) as session:
        first = await session.start_turn(TurnRequest("request"))
        result = await asyncio.wait_for(first.wait(), 3)
        events = await collect(first)
        assert result.status == TurnStatus.PAUSED and result.stop_reason == "provider_retry_exhausted"
        assert len(provider.requests) == 3 and len(result.run_ids) == 1
        assert events[-1].kind == "turn.paused" and "private failure" not in repr((events, result))
        second = await session.start_turn(TurnRequest("continue"))
        assert (await second.wait()).final_text == "recovered"


async def test_cancel_foreground_shell_reaps_process_group_before_next_turn(tmp_path, monkeypatch):
    import os
    import shutil
    import sys

    from agentlab.shell.jobs import ShellJobManager

    if sys.platform != "darwin" or not shutil.which("sandbox-exec"):
        pytest.skip("macOS Seatbelt sandbox required")

    workspace = tmp_path / "project"
    workspace.mkdir()
    waiting = asyncio.Event()
    jobs = []
    original = ShellJobManager.wait

    async def observe(self, job, timeout_ms):
        jobs.append(job)
        waiting.set()
        return await original(self, job, timeout_ms)

    monkeypatch.setattr(ShellJobManager, "wait", observe)
    provider = FakeProvider([FakeTurn(tool_calls=[ToolCall("bash", "Bash", {"command": "sleep 10"})]),
                             FakeTurn(content="next")])
    async with open_session(ExecutionConfig(workspace, 5), provider=provider) as session:
        handle = await session.start_turn(TurnRequest("sleep 10"))

        async def approve_sleep():
            async for event in handle.events():
                if event.kind == "decision.requested":
                    prompt = event.payload
                    assert prompt.tool == "Bash" and prompt.preview == "sleep 10"
                    await handle.respond(prompt.id, DecisionResponse(action="approve"))

        async with asyncio.TaskGroup() as group:
            group.create_task(approve_sleep())
            await asyncio.wait_for(waiting.wait(), 4)
            await asyncio.wait_for(handle.cancel(), 4)
        assert (await handle.wait()).status == TurnStatus.CANCELLED
        assert len(jobs) == 1 and jobs[0].completion.done()
        with pytest.raises(ProcessLookupError):
            os.killpg(jobs[0].record.pid, 0)
        next_turn = await session.start_turn(TurnRequest("next"))
        assert (await next_turn.wait()).final_text == "next"


async def test_multiple_choice_responses_preserve_each_selection(tmp_path):
    import json

    question = {"question": "Choose", "options": [{"label": "A"}, {"label": "B"}], "multiSelect": True}
    provider = FakeProvider([
        FakeTurn(tool_calls=[ToolCall("q", "AskUserQuestion", {"questions": [question]})]),
        FakeTurn(content="done"),
    ])
    async with open_session(ExecutionConfig(tmp_path, 3), provider=provider) as session:
        handle = await session.start_turn(TurnRequest("choose"))
        async for event in handle.events():
            if event.kind == "decision.requested":
                prompt = event.payload
                assert prompt.questions[0].multiple
                for invalid in ((), ("A", "A"), ("A", "C")):
                    assert not await handle.respond(prompt.id, DecisionResponse(action="answer", answers=(invalid,)))
                assert await handle.respond(prompt.id, DecisionResponse(action="answer", answers=(("A", "B"),)))
        assert (await handle.wait()).final_text == "done"
        answer = next(m for m in provider.requests[-1]["messages"] if m["role"] == "tool")
        assert json.loads(answer["content"].splitlines()[-1])["questions"][0]["selected"] == ["A", "B"]


async def test_host_reusable_after_close_error(tmp_path, monkeypatch):
    async def broken_close(self):
        raise RuntimeError("cleanup failure")

    host = ExecutionHost()
    config = ExecutionConfig(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr("agentlab.runtime.engine.McpManager.close", broken_close)
        with pytest.raises(RuntimeError, match="cleanup failure"):
            async with host.open_session(config, provider=FakeProvider([])) as session:
                sid = session.session_id
    async with host.open_session(config, resume_session=sid, provider=FakeProvider([])) as session:
        assert session.session_id == sid
    await host.close()


async def test_shell_retry_explains_scope_to_approver(tmp_path):
    from agentlab.core.models import ApprovalDecision
    from agentlab.runtime.decisions import DecisionBroker
    from agentlab.tools import ToolResult, ToolStatus
    from agentlab_server.execution import _prompt
    from tests.test_agent import make_agent

    prompts = []

    async def approve(call, decision):
        broker = DecisionBroker(timeout=0.01)
        broker.set_listener(lambda request: prompts.append(_prompt(request)) if request else None)
        await broker.approve_tool(call, decision)
        return ApprovalDecision.deny()

    from agentlab.security.models import PermissionMode
    agent = make_agent(tmp_path, FakeProvider([]), mode=PermissionMode.DEFAULT, approve=approve)
    call = ToolCall("read", "Bash", {"command": "pwd"})
    error = ToolResult(ToolStatus.ERROR, "blocked", {"shell_outcome": "sandbox_blocked"})
    try:
        await agent.executor._maybe_retry_shell_after_sandbox_failure(None, call, None, error)
        assert len(prompts) == 1 and "沙箱外" in prompts[0].preview
        assert call.arguments == {"command": "pwd"}
    finally:
        agent.session.close()

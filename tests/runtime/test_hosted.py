import asyncio
import os

import pytest

from agentlab.core.tool_executor import PlannedToolCall
from agentlab.providers.base import ToolCall
from agentlab.providers.connections import resolve_api_key
from agentlab.runtime import AgentLabRuntime, PromptSubmission, RuntimeMode
from agentlab.security.models import PermissionMode
from agentlab.session.session import SessionRuntime
from agentlab.tools.base import ToolExecutionContext, ToolStatus
from tests.conftest import FakeProvider, FakeTurn


async def test_hosted_turn_never_wakes_scheduler_goal_or_workers(tmp_path):
    provider = FakeProvider([FakeTurn(content="one")])
    runtime = AgentLabRuntime(cwd=tmp_path, provider=provider, mode=RuntimeMode.HOSTED)
    try:
        assert runtime.permission_mode == PermissionMode.DEFAULT
        task = runtime.store.tasks.create(subject="not autonomous")
        runtime.store.set_goal("simulate existing state")
        result = await runtime.run_prompt("start")
        await runtime.emit("agent_finished", {"background": True, "agent_id": "old"})
        assert not runtime.dispatch.pending and runtime.dispatch.task is None
        assert not runtime.task_scheduler.running
        assert runtime.store.current_goal().evaluated_turns == 0
        assert runtime.store.tasks.get(task.id).status == "pending"
        assert len(provider.requests) == 1 and result.final_text == "one"
        with pytest.raises(RuntimeError):
            runtime.resume_scheduler()
        with pytest.raises(RuntimeError):
            await runtime.submit(PromptSubmission("queued", "queued"))
        with pytest.raises(RuntimeError):
            await runtime.start_subagent("explore", "hidden")
        with pytest.raises(RuntimeError):
            await runtime.run_background_notification({"agent_id": "old"})
        with pytest.raises(ValueError):
            runtime.set_permission_mode(PermissionMode.AUTO)
        with pytest.raises(RuntimeError):
            runtime.trust_current_workspace_settings()
        sid = runtime.session_id
    finally:
        await runtime.close()

    with pytest.raises(ValueError, match="autonomous goal"):
        AgentLabRuntime(cwd=tmp_path, mode=RuntimeMode.HOSTED, resume_session=sid)
    store = SessionRuntime(tmp_path, sid, hosted=True)
    store.close()


async def test_hosted_tool_limits_are_enforced_beyond_schema(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTLAB_ENABLE_TEAMS", "1")
    (tmp_path / ".mcp.json").write_text('{"mcpServers":{"example":{"command":"disabled","alwaysLoad":true}}}')
    runtime = AgentLabRuntime(cwd=tmp_path, mode=RuntimeMode.HOSTED, provider=FakeProvider([]))
    try:
        agent = runtime.ensure_agent()
        cfg = runtime.run_config
        assert not runtime.mcp_manager.configured
        assert not cfg.teams_enabled and not cfg.shell_config.background_on_timeout
        schemas = {s["function"]["name"]: s["function"] for s in runtime.registry.schemas(
            runtime.permission_mode, run_config=cfg
        )}
        assert "run_in_background" not in schemas["Bash"]["parameters"]["properties"]
        ctx = ToolExecutionContext(run_config=cfg)
        for tool in ("Agent", "SendMessage", "TeamMessage", "mcp_call_tool", "mcp__example__tool"):
            assert tool not in schemas
            result = await runtime.registry.run_validated(tool, {}, ctx)
            assert result.status == ToolStatus.DENIED
        args = {"command": "echo no", "run_in_background": True}
        _, decision, _ = agent.executor.plan("id", ToolCall("job", "Bash", args))
        assert decision.value == "deny"
        result = await runtime.registry.run_validated("Bash", args, ctx)
        assert result.status == ToolStatus.DENIED and not runtime.store.shell_jobs.active
    finally:
        await runtime.close()


async def test_hosted_plan_is_still_restricted_after_reopen(tmp_path):
    runtime = AgentLabRuntime(cwd=tmp_path, mode=RuntimeMode.HOSTED, provider=FakeProvider([]))
    runtime.set_permission_mode(PermissionMode.PLAN)
    sid = runtime.session_id
    await runtime.close()
    resumed = AgentLabRuntime(cwd=tmp_path, mode=RuntimeMode.HOSTED, provider=FakeProvider([]),
                              permission_mode=PermissionMode.DEFAULT, resume_session=sid)
    try:
        assert resumed.ensure_agent().permission_mode == resumed.permission_mode == PermissionMode.PLAN
        assert resumed.store.latest_plan().status == "entered"
    finally:
        await resumed.close()


async def test_hosted_credentials_are_snapshotted_without_process_writes(tmp_path, monkeypatch, deepseek_web):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    seen = []

    def factory(selection, *, cwd, env):
        seen.append(resolve_api_key(selection.provider_id, cwd=cwd, env=env).api_key)
        return FakeProvider([])

    monkeypatch.setattr("agentlab.runtime.engine.create_provider", factory)
    runtimes = []
    try:
        for name in ("one", "two"):
            workspace = tmp_path / name
            workspace.mkdir()
            dotenv = workspace / ".env"
            dotenv.write_text(f"TEST_PREFIX={name}\nDEEPSEEK_API_KEY=${{TEST_PREFIX}}-fake\n")
            runtime = AgentLabRuntime(cwd=workspace, model="deepseek/deepseek-v4-flash", mode=RuntimeMode.HOSTED)
            runtimes.append(runtime)
            dotenv.write_text("DEEPSEEK_API_KEY=changed\n")
        for runtime in runtimes:
            assert runtime.credential_source == "environment"
            runtime.ensure_agent()
            deepseek_web.enqueue(results=[])
            result = await runtime.registry.run_validated("web_search", {"query": "public docs"})
            assert result.status == ToolStatus.OK
        assert [request.headers["Authorization"] for request in deepseek_web.requests] == [
            "Bearer one-fake", "Bearer two-fake"
        ]
        assert seen == ["one-fake", "two-fake"]
        assert "DEEPSEEK_API_KEY" not in os.environ
    finally:
        await asyncio.gather(*(r.close() for r in runtimes))


@pytest.mark.parametrize("injected", [True, False])
async def test_provider_ownership_and_cleanup_even_if_mcp_close_fails(tmp_path, monkeypatch, injected):
    closed = []

    class Provider(FakeProvider):
        async def aclose(self):
            closed.append(True)

    async def broken_close():
        raise RuntimeError("MCP cleanup")

    provider = Provider([])
    monkeypatch.setattr("agentlab.runtime.engine.create_provider", lambda *args, **kw: provider)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-only")
    runtime = AgentLabRuntime(cwd=tmp_path, mode=RuntimeMode.HOSTED, model="deepseek/deepseek-v4-flash",
                              provider=provider if injected else None)
    runtime.ensure_agent()
    monkeypatch.setattr(runtime.mcp_manager, "close", broken_close)
    with pytest.raises(RuntimeError, match="MCP cleanup"):
        await runtime.close()
    assert len(closed) == (0 if injected else 1)
    SessionRuntime(tmp_path, runtime.session_id, hosted=True).close()


def test_failed_initialization_releases_writer(tmp_path, monkeypatch):
    store = SessionRuntime(tmp_path, hosted=True)
    store.close()
    with monkeypatch.context() as patch:
        def broken(*args, **kwargs):
            raise RuntimeError("invalid registry")
        patch.setattr("agentlab.runtime.engine.create_default_registry", broken)
        with pytest.raises(RuntimeError, match="invalid registry"):
            AgentLabRuntime(cwd=tmp_path, mode=RuntimeMode.HOSTED, resume_session=store.session_id)
    SessionRuntime(tmp_path, store.session_id, hosted=True).close()


async def test_tool_start_event_precedes_execution(tmp_path, monkeypatch):
    events = []
    provider = FakeProvider([FakeTurn(tool_calls=[ToolCall("r", "Read", {"file_path": str(tmp_path / "file")})]),
                             FakeTurn(content="done")])
    (tmp_path / "file").write_text("read me")

    async def collect(kind, _):
        if kind in ("tool_requested", "tool_started", "tool_finished"):
            events.append(kind)

    runtime = AgentLabRuntime(cwd=tmp_path, mode=RuntimeMode.HOSTED, provider=provider, event_sink=collect)
    try:
        tool = runtime.registry.get("Read")
        original = tool.run

        async def read(*args, **kwargs):
            events.append("executing")
            return await original(*args, **kwargs)

        monkeypatch.setattr(tool, "run", read)
        await runtime.run_prompt("read")
        assert events == ["tool_requested", "tool_started", "executing", "tool_finished"]
    finally:
        await runtime.close()


async def test_failed_parallel_read_cleans_up_siblings_before_return(tmp_path):
    runtime = AgentLabRuntime(cwd=tmp_path, mode=RuntimeMode.HOSTED, provider=FakeProvider([]))
    entered = asyncio.Event()
    exited = asyncio.Event()

    async def on_start(item):
        if item.tool_call.id == "slow":
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                exited.set()
        await entered.wait()
        raise RuntimeError("cannot start read")

    try:
        agent = runtime.ensure_agent()
        assert not agent.context._format_agent_registry_snapshot()
        planned = []
        for name in ("slow", "failed"):
            call = ToolCall(name, "Read", {"file_path": str(tmp_path / name)})
            step, decision, _ = agent.executor.plan("run", call)
            planned.append(PlannedToolCall(step, call, decision))
        with pytest.raises(ExceptionGroup) as error:
            await asyncio.wait_for(agent.executor.execute_many(planned, on_start=on_start), 2)
        assert str(error.value.exceptions[0]) == "cannot start read"
        assert exited.is_set()
    finally:
        await runtime.close()

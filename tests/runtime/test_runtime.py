from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from agentlab.core.models import AgentRunConfig, ApprovalDecision
from agentlab.providers.base import ProviderResponse
from agentlab.providers.connections import CredentialResolution, ModelSelection
from agentlab.runtime import AgentLabRuntime, RuntimeBusyError
from agentlab.security.models import PermissionContext, PermissionMode
from agentlab.session.session import SessionRuntime
from agentlab.shell.config import ShellConfig
from tests.conftest import FakeProvider, FakeTurn, init_git_repo


def test_runtime_defaults_to_auto_and_explicit_mode_overrides_settings(tmp_path: Path) -> None:
    runtime = AgentLabRuntime(cwd=tmp_path, provider=FakeProvider([]))
    assert runtime.permission_mode == PermissionMode.AUTO
    runtime.store.close()
    settings = tmp_path / "home" / ".agentlab" / "settings.json"
    settings.parent.mkdir(parents=True, exist_ok=True)
    settings.write_text(json.dumps({"permissions": {"defaultMode": "plan"}}))
    configured = AgentLabRuntime(cwd=tmp_path, provider=FakeProvider([]))
    assert configured.permission_mode == PermissionMode.PLAN
    configured.store.close()
    explicit = AgentLabRuntime(cwd=tmp_path, provider=FakeProvider([]), permission_mode=PermissionMode.DEFAULT)
    assert explicit.permission_mode == PermissionMode.DEFAULT
    explicit.store.close()


def test_leaving_plan_suspends_draft_and_keeps_runtime_agent_and_context_in_sync(tmp_path: Path) -> None:
    runtime = AgentLabRuntime(cwd=tmp_path, provider=FakeProvider([]), permission_mode=PermissionMode.DEFAULT)
    runtime.set_permission_mode(PermissionMode.PLAN)
    draft = runtime.store.latest_plan()
    runtime.store.plans.write(draft.slug, "# Draft")
    runtime.set_permission_mode(PermissionMode.AUTO)
    agent = runtime.ensure_agent()
    assert runtime.permission_mode == agent.permission_mode == PermissionMode.AUTO
    assert runtime.store.latest_plan().status == "suspended"
    assert runtime.run_config.plan_write_path == ""
    assert not any(item.get("metadata", {}).get("source") == "active_plan" for item in runtime.store.context_injections())
    session_id = runtime.store.session_id
    runtime.store.close()
    resumed = AgentLabRuntime(cwd=tmp_path, provider=FakeProvider([]), resume_session=session_id)
    assert resumed.ensure_agent().permission_mode == PermissionMode.AUTO
    resumed.set_permission_mode(PermissionMode.PLAN)
    assert resumed.store.latest_plan().slug == draft.slug
    assert resumed.store.latest_plan().markdown == "# Draft"
    resumed.store.close()


@pytest.mark.parametrize("mode,expected", [(None, PermissionMode.PLAN), (PermissionMode.AUTO, PermissionMode.AUTO)])
def test_resume_preserves_active_plan_unless_user_explicitly_selects_execution_mode(tmp_path: Path, mode, expected) -> None:
    session = SessionRuntime(tmp_path)
    draft = session.enter_plan_mode()
    session.plans.write(draft.slug, "# Draft")
    session_id = session.session_id
    session.close()
    runtime = AgentLabRuntime(cwd=tmp_path, provider=FakeProvider([]), permission_mode=mode, resume_session=session_id)
    assert runtime.ensure_agent().permission_mode == runtime.permission_mode == expected
    assert runtime.store.latest_plan().status == ("entered" if mode is None else "suspended")
    runtime.store.close()


@pytest.mark.asyncio
async def test_runtime_runs_prompt_and_direct_shell_through_one_event_boundary(tmp_path: Path) -> None:
    init_git_repo(tmp_path)
    events: list[tuple[str, dict]] = []

    async def emit(event: str, payload: dict) -> None:
        events.append((event, payload))

    async def approve(*_: object) -> ApprovalDecision:
        return ApprovalDecision.approve()

    runtime = AgentLabRuntime(
        cwd=tmp_path,
        provider=FakeProvider([FakeTurn(content="done"), FakeTurn(content="follow-up done")]),
        permission_mode=PermissionMode.DEFAULT,
        approve_callback=approve,
        event_sink=emit,
        run_config=AgentRunConfig(shell_config=ShellConfig()),
    )

    result = await runtime.run_prompt("inspect @README.md", "inspect expanded README")
    shell = await runtime.run_shell("printf hello")
    follow_up = await runtime.run_prompt("what just ran?", "what just ran?")

    assert result.final_text == "done"
    assert follow_up.final_text == "follow-up done"
    assert "STDOUT:\nhello" in shell.output
    shell_events = [name for name, payload in events if payload.get("run_id", "").startswith("shell-")]
    assert shell_events.index("tool_started") < shell_events.index("tool_finished")
    assert "permission_requested" not in shell_events
    direct_result = next(message for message in runtime.store.messages() if message.get("metadata", {}).get("direct_shell_result"))
    assert direct_result["role"] == "assistant"
    assert not [message for message in runtime.store.messages() if message.get("role") == "tool" and str(message.get("tool_call_id") or "").startswith("shell-call-")]
    assert not [message for message in runtime.provider.requests[-1]["messages"] if message.get("role") == "tool"]
    await runtime.close()


def test_runtime_rechecks_credentials_after_provider_switch(tmp_path: Path, monkeypatch) -> None:
    """An existing agent must not hide a missing key after a provider switch."""

    runtime = AgentLabRuntime(cwd=tmp_path, model="openai/gpt-5.6-terra", provider=FakeProvider([]))
    try:
        runtime.ensure_agent()
        runtime._provider_injected = False
        monkeypatch.setattr(
            "agentlab.runtime.engine.selection_from_preferences",
            lambda **_kwargs: ModelSelection("deepseek", "deepseek-v4-flash"),
        )
        monkeypatch.setattr("agentlab.runtime.engine.persist_default_selection", lambda _selection: None)
        monkeypatch.setattr(
            "agentlab.runtime.engine.resolve_api_key",
            lambda *_args, **_kwargs: CredentialResolution(None, "missing"),
        )

        runtime.set_model("deepseek/deepseek-v4-flash")

        assert runtime.provider is None
        assert runtime.agent is None
        with pytest.raises(RuntimeError, match="Provider is not configured"):
            runtime.ensure_agent()
    finally:
        runtime.store.close()


def test_runtime_rebuilds_provider_when_custom_connection_changes(tmp_path: Path, monkeypatch) -> None:
    """The model ID alone is not enough to safely reuse a Custom provider."""

    first = FakeProvider([])
    second = FakeProvider([])
    runtime = AgentLabRuntime(cwd=tmp_path, model="openai/gpt-5.6-terra", provider=first)
    try:
        runtime._provider_injected = False
        runtime.model_selection = ModelSelection("custom", "shared-model", custom_profile_id="custom-a")
        runtime.provider = first
        target = ModelSelection("custom", "shared-model", custom_profile_id="custom-b")
        monkeypatch.setattr("agentlab.runtime.engine.persist_default_selection", lambda _selection: None)
        monkeypatch.setattr("agentlab.runtime.engine.persist_recent_selection", lambda _selection: None)
        monkeypatch.setattr("agentlab.runtime.engine.resolve_api_key", lambda *_args, **_kwargs: CredentialResolution("key", "stored"))
        monkeypatch.setattr("agentlab.runtime.engine.create_provider", lambda *_args, **_kwargs: second)

        runtime.set_model(target)

        assert runtime.provider is second
        event = next(event for event in reversed(runtime.store.load()) if event.type == "model_selection")
        assert event.payload["profile"] == "custom-b"
    finally:
        runtime.store.close()


@pytest.mark.asyncio
async def test_runtime_compact_holds_lock_and_cancel_leaves_no_boundary(tmp_path: Path) -> None:
    class GatedCompactionProvider(FakeProvider):
        def __init__(self) -> None:
            super().__init__([])
            self.entered = asyncio.Event()
            self.release = asyncio.Event()

        async def complete_compaction(self, messages, *, model, run_config=None):
            self.compaction_requests.append({"messages": messages, "model": model, "run_config": run_config})
            self.entered.set()
            await self.release.wait()
            return ProviderResponse("summary", [])

    provider = GatedCompactionProvider()
    runtime = AgentLabRuntime(cwd=tmp_path, provider=provider)
    runtime.store.append_message({"role": "user", "content": "old request"})
    runtime.store.append_message({"role": "assistant", "content": "old response"})

    task = asyncio.create_task(runtime.compact())
    await asyncio.wait_for(provider.entered.wait(), timeout=1)
    assert runtime.busy
    with pytest.raises(RuntimeBusyError):
        await runtime.run_prompt("next request")

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert runtime.store.latest_compaction() is None
    await runtime.close()


def test_runtime_records_effective_permission_policy_snapshot(tmp_path: Path) -> None:
    runtime = AgentLabRuntime(
        cwd=tmp_path,
        provider=FakeProvider([]),
        permission_mode=PermissionMode.AUTO,
        run_config=AgentRunConfig(permission_context=PermissionContext(mode=PermissionMode.AUTO, auto_review_model="review-model")),
    )

    snapshots = [event.payload for event in runtime.store.load() if event.type == "security_event" and event.payload.get("event") == "effective_permission_policy"]

    assert snapshots
    assert snapshots[-1]["effective_permission_mode"] == "auto"
    assert snapshots[-1]["approval_reviewer"] == "auto_review"
    assert snapshots[-1]["auto_review_model"] == "review-model"


@pytest.mark.asyncio
async def test_runtime_background_notification_uses_synthetic_system_message(tmp_path: Path) -> None:
    events: list[tuple[str, dict]] = []

    async def emit(event: str, payload: dict) -> None:
        events.append((event, payload))

    runtime = AgentLabRuntime(
        cwd=tmp_path,
        provider=FakeProvider([FakeTurn(content="Background result processed.")]),
        event_sink=emit,
    )

    result = await runtime.run_background_notification(
        {"source": "background_agent_notification", "workers": [{"agent_id": "agent-1", "status": "completed"}]}
    )

    assert result.final_text == "Background result processed."
    assert any(event == "run_started" and payload.get("internal_notification") for event, payload in events)
    assert not [message for message in runtime.store.messages() if message.get("role") == "user"]
    assert any(message.get("metadata", {}).get("source") == "background_agent_notification" for message in runtime.store.messages())
    await runtime.close()


@pytest.mark.asyncio
async def test_side_question_streams_without_tools_or_session_persistence(tmp_path: Path) -> None:
    provider = FakeProvider([FakeTurn(content="main context"), FakeTurn(content="side answer")])
    runtime = AgentLabRuntime(cwd=tmp_path, provider=provider)
    await runtime.run_prompt("remember this")
    before_events = runtime.store.load()
    events = [event async for event in runtime.stream_side_question("what is the context?")]

    assert [event.type for event in events] == ["started", "delta", "delta", "completed"]
    request = provider.requests[-1]
    assert request["tools"] == []
    assert any(message.get("content") == "remember this" for message in request["messages"])
    assert runtime.store.load() == before_events
    await runtime.close()


@pytest.mark.asyncio
async def test_runtime_owns_background_subagent_start_and_stop(tmp_path: Path) -> None:
    events: list[str] = []

    async def emit(event: str, payload: dict) -> None:
        events.append(event)

    runtime = AgentLabRuntime(cwd=tmp_path, provider=FakeProvider([FakeTurn(content="inspected")]), event_sink=emit)
    record = await runtime.start_subagent("explore", "Inspect the workspace")

    assert runtime.store.get_agent(record.agent_id) is not None
    assert "agent_started" in events
    assert await runtime.stop_subagent(record.agent_id) in {True, False}
    await runtime.close()

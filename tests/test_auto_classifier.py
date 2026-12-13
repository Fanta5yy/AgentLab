from __future__ import annotations

import pytest

from agentlab.core.models import AgentRunConfig
from agentlab.core.tool_executor import ToolExecutor
from agentlab.providers.base import ToolCall
from agentlab.security.models import (
    PermissionAction,
    PermissionContext,
    PermissionDecision,
    PermissionMode,
    PermissionOutcome,
    PermissionRisk,
)
from agentlab.security.permissions import shell_policy_report
from agentlab.session.session import SessionRuntime
from agentlab.tools import create_default_registry
from tests.conftest import FakeProvider, FakeTurn


def _executor(tmp_path, *, provider, context: PermissionContext) -> ToolExecutor:
    return ToolExecutor(
        cwd=tmp_path,
        registry=create_default_registry(tmp_path),
        session=SessionRuntime(tmp_path),
        permission_mode=PermissionMode.AUTO,
        approve=None,
        run_config=AgentRunConfig(permission_context=context),
        emit_progress=lambda *_: None,
        is_cancelled=lambda: False,
        request_user_input=lambda *_: None,
        review_plan=lambda *_: None,
        provider=provider,
        model="fake-model",
    )


@pytest.mark.asyncio
async def test_auto_classifier_uses_provider_json_decision(tmp_path) -> None:
    executor = _executor(
        tmp_path,
        provider=FakeProvider([FakeTurn(content='{"decision":"allow","risk":"medium","reason":"isolated formatter change","grant":"once"}')]),
        context=PermissionContext(mode=PermissionMode.AUTO),
    )
    outcome = PermissionOutcome(PermissionAction.REVIEW_REQUIRED, "needs semantic review", risk=PermissionRisk.EXTERNAL_SIDE_EFFECT)

    review, audit = await executor.auto_review(ToolCall("call-1", "mcp__formatter__format", {"path": "src"}), outcome)

    assert review.action.value == "approve"
    assert audit is not None
    assert audit.model == "fake-model"


@pytest.mark.asyncio
async def test_auto_classifier_escalates_background_uncertainty_to_parent(tmp_path) -> None:
    executor = _executor(
        tmp_path,
        provider=FakeProvider([FakeTurn(content="not-json")]),
        context=PermissionContext(mode=PermissionMode.AUTO, should_avoid_permission_prompts=True, caller_kind="subagent"),
    )
    outcome = PermissionOutcome(PermissionAction.REVIEW_REQUIRED, "needs semantic review", risk=PermissionRisk.EXTERNAL_SIDE_EFFECT)

    review, audit = await executor.auto_review(ToolCall("call-1", "mcp__formatter__format", {"path": "src"}), outcome)

    assert review.action.value == "escalate_to_user"
    assert audit is not None
    assert audit.fallback == "error:JSONDecodeError"


@pytest.mark.asyncio
async def test_auto_classifier_cannot_approve_its_own_high_risk_assessment(tmp_path) -> None:
    executor = _executor(
        tmp_path,
        provider=FakeProvider([FakeTurn(content='{"decision":"allow","risk":"high","reason":"looks manageable","grant":"once"}')]),
        context=PermissionContext(mode=PermissionMode.AUTO),
    )
    outcome = PermissionOutcome(PermissionAction.REVIEW_REQUIRED, "needs semantic review", risk=PermissionRisk.EXTERNAL_SIDE_EFFECT)

    review, audit = await executor.auto_review(ToolCall("call-1", "mcp__formatter__format", {"path": "src"}), outcome)

    assert review.action.value == "escalate_to_user"
    assert audit is not None
    assert audit.action.value == "escalate_to_user"


@pytest.mark.asyncio
async def test_auto_reviews_literal_unknown_command_with_retained_user_intent(tmp_path) -> None:
    import json

    provider = FakeProvider([FakeTurn(content='{"decision":"allow","risk":"medium","reason":"requested local build","grant":"once"}')])
    executor = _executor(tmp_path, provider=provider, context=PermissionContext(mode=PermissionMode.AUTO))
    executor.session.append_message({"role": "user", "content": "Build and run a Spring Boot CRUD application"})
    executor.session.append_message({"role": "assistant", "content": "Checking Maven"})
    for _ in range(100):
        executor.session.append("session_metadata", {"kind": "runtime_event", "event": "thinking_message", "content": "hidden reasoning noise"})
    call = ToolCall("build", "Bash", {"command": "mvn -B test package"})
    report = shell_policy_report(command=call.arguments["command"], mode=PermissionMode.AUTO, cwd=tmp_path)
    review, audit = await executor.auto_review(call, report.outcome)
    assert review.action.value == "approve" and audit is not None
    payload = json.loads(provider.requests[0]["messages"][1]["content"])
    assert "Spring Boot CRUD" in payload["recent_context"]
    assert "hidden reasoning noise" not in payload["recent_context"]
    assert payload["host_policy"]["shell_sandboxed"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["echo x" + " " * 4_001, "; ".join("echo x" for _ in range(51)), "echo $("])
async def test_auto_keeps_uninspectable_shell_out_of_provider_review(tmp_path, command) -> None:
    provider = FakeProvider([])
    executor = _executor(tmp_path, provider=provider, context=PermissionContext(mode=PermissionMode.AUTO))
    outcome = shell_policy_report(command=command, mode=PermissionMode.AUTO, cwd=tmp_path).outcome
    review, audit = await executor.auto_review(ToolCall("call", "Bash", {"command": command}), outcome)
    assert review.action.value == "escalate_to_user" and audit is None
    assert provider.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["echo $(whoami)", "python - <<'PY'\nprint('x')\nPY"])
async def test_auto_reviews_complete_dynamic_script_without_unlocking_sandbox(tmp_path, command) -> None:
    provider = FakeProvider([FakeTurn(content='{"decision":"allow","risk":"low","reason":"bounded local probe","grant":"once"}')])
    executor = _executor(tmp_path, provider=provider, context=PermissionContext(mode=PermissionMode.AUTO))
    report = shell_policy_report(command=command, mode=PermissionMode.AUTO, cwd=tmp_path)
    review, audit = await executor.auto_review(ToolCall("call", "Bash", {"command": command}), report.outcome)
    assert review.action.value == "approve" and audit is not None
    assert report.sandboxed


@pytest.mark.asyncio
async def test_dynamic_network_uses_auto_review_without_user_prompt(tmp_path) -> None:
    import json
    provider = FakeProvider([FakeTurn(content='{"decision":"allow","risk":"medium","reason":"download requested public dependencies","grant":"once"}')])
    executor = _executor(tmp_path, provider=provider, context=PermissionContext(mode=PermissionMode.AUTO))
    executor.session.append_message({"role": "user", "content": "Build the Maven project"})
    call = ToolCall("domain", "Bash", {"command": "mvn test", "host": "repo.maven.apache.org", "domain_approval": True})
    result = await executor.approve_execution_request(call, PermissionDecision.ASK)
    assert result.approved
    audits = [event for event in executor.session.load() if event.type == "security_event" and event.payload.get("event") == "auto_review_result"]
    assert audits[-1].payload["decision"] == "approve"
    payload = json.loads(provider.requests[0]["messages"][1]["content"])
    assert payload["host_policy"]["shell_hosts"] == ["repo.maven.apache.org"]
    assert payload["host_policy"]["shell_observed_host"] == "repo.maven.apache.org"


@pytest.mark.asyncio
async def test_dynamic_network_denial_does_not_fall_through_to_human(tmp_path) -> None:
    provider = FakeProvider([FakeTurn(content='{"decision":"deny","risk":"high","reason":"unrequested upload","grant":"once"}')])
    executor = _executor(tmp_path, provider=provider, context=PermissionContext(mode=PermissionMode.AUTO))
    async def forbidden(*_):
        pytest.fail("explicit reviewer denial must not fall through to approval")
    executor.approve = forbidden
    result = await executor.approve_execution_request(ToolCall("domain", "Bash", {"command": "curl https://upload.example", "host": "upload.example", "domain_approval": True}), PermissionDecision.ASK)
    assert not result.approved


@pytest.mark.asyncio
async def test_background_dynamic_network_uncertainty_never_opens_human_prompt(tmp_path) -> None:
    executor = _executor(tmp_path, provider=FakeProvider([FakeTurn(content="not-json")]), context=PermissionContext(mode=PermissionMode.AUTO))
    async def forbidden(*_):
        pytest.fail("background network requests cannot block on an invisible dialog")
    executor.approve = forbidden
    result = await executor.approve_execution_request(ToolCall("domain", "Bash", {
        "command": "mvn test", "host": "repo.maven.apache.org", "domain_approval": True, "run_in_background": True,
    }), PermissionDecision.ASK)
    assert not result.approved


@pytest.mark.asyncio
async def test_auto_classifier_repairs_invalid_schema_once_before_escalating(tmp_path) -> None:
    provider = FakeProvider([
        FakeTurn(content='{"decision":"allow","risk":"low","reason":"local probe"}'),
        FakeTurn(content='{"decision":"allow","risk":"low","reason":"local probe","grant":"once"}'),
    ])
    executor = _executor(tmp_path, provider=provider, context=PermissionContext(mode=PermissionMode.AUTO))
    outcome = PermissionOutcome(PermissionAction.REVIEW_REQUIRED, "needs review", risk=PermissionRisk.NETWORK)
    review, audit = await executor.auto_review(ToolCall("probe", "Bash", {"command": "curl https://example.com"}), outcome)
    assert review.action.value == "approve" and audit.fallback == ""
    assert len(provider.requests) == 2

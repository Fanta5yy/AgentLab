from __future__ import annotations

import pytest

from agentlab.core.models import AgentRunConfig
from agentlab.core.tool_executor import ToolExecutor
from agentlab.permissions import PermissionAction, PermissionContext, PermissionMode, PermissionOutcome, PermissionRisk
from agentlab.providers import ToolCall
from agentlab.session_runtime import SessionRuntime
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

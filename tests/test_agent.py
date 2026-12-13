from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from agentlab.context.prompting import PROMPT_SCHEMA_VERSION
from agentlab.core.agent import CodingAgent
from agentlab.core.models import (
    AgentRunConfig,
    ApprovalDecision,
    PlanDecision,
    PlanReviewResult,
    SandboxReviewDecision,
    StopReason,
    UsageInfo,
)
from agentlab.providers.base import LLMProvider, ProviderCompaction, ProviderEvent, ProviderResponse, ToolCall
from agentlab.providers.deepseek import DeepSeekProvider
from agentlab.security.models import PermissionDecision, PermissionMode
from agentlab.session.session import SessionRuntime
from agentlab.shell.config import ShellConfig
from agentlab.tools import Tool, ToolRegistry, ToolResult, ToolStatus, create_default_registry
from agentlab.tools.base import ToolExecutionContext
from tests.conftest import FakeProvider, FakeTurn, init_git_repo

PLAN_SCHEMA_NAMES = {
    "edit_file",
    "read_file",
    "read_tool_result",
    "read_artifact",
    "list_dir",
    "search_text",
    "glob_files",
    "web_search",
    "web_fetch",
    "Bash",
    "ShellJobRead",
    "mcp_list_servers",
    "mcp_list_tools",
    "mcp_call_tool",
    "AskUserQuestion",
    "ExitPlanMode",
    "TaskList",
    "TaskGet",
    "write_file",
    "edit_file",
}


async def approve_all(*_: object) -> ApprovalDecision:
    return ApprovalDecision(approved=True, remember="none")


async def deny_all(*_: object) -> ApprovalDecision:
    return ApprovalDecision(approved=False, remember="none")


async def emit_noop(*_: object) -> None:
    return None


async def approve_once_session(*_: object) -> ApprovalDecision:
    return ApprovalDecision(approved=True, remember="session")


async def guide_instead(*_: object) -> ApprovalDecision:
    return ApprovalDecision.guidance("不要安装依赖，先只跑现有测试")


async def approve_sandbox(*_: object) -> SandboxReviewDecision:
    return SandboxReviewDecision(approved=True)


async def deny_sandbox(*_: object) -> SandboxReviewDecision:
    return SandboxReviewDecision(approved=False)


def make_agent(
    tmp_path: Path,
    provider: FakeProvider,
    registry: ToolRegistry | None = None,
    mode: PermissionMode = PermissionMode.DEFAULT,
    approve=approve_all,
    run_config: AgentRunConfig | None = None,
    request_user_input=None,
    review_plan=None,
    review_sandbox=None,
    session: SessionRuntime | None = None,
    emit=emit_noop,
) -> CodingAgent:
    return CodingAgent(
        cwd=tmp_path,
        model="fake-model",
        provider=provider,
        registry=registry or create_default_registry(tmp_path),
        session=session or SessionRuntime(tmp_path),
        permission_mode=mode,
        approve=approve,
        emit=emit,
        request_user_input=request_user_input,
        review_plan=review_plan,
        review_sandbox=review_sandbox,
        run_config=run_config,
    )


@pytest.mark.asyncio
async def test_agent_reads_file_with_tool_call(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("hello", encoding="utf-8")
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("call-1", "read_file", {"file_path": "README.md"})]),
            FakeTurn(content="README says hello."),
        ]
    )
    result = await make_agent(tmp_path, provider).run("read README")
    assert result.final_text == "README says hello."
    assert provider.requests[0]["tools"]
    assert result.model_calls == 2
    assert result.verifications == 0
    assert not provider.verification_requests


@pytest.mark.asyncio
async def test_serial_mutation_segments_all_have_durable_tool_steps(tmp_path: Path) -> None:
    calls = [
        ToolCall(f"write-{index}", "Write", {"file_path": str(tmp_path / f"{index}.txt"), "content": str(index)})
        for index in range(4)
    ]
    agent = make_agent(
        tmp_path, FakeProvider([FakeTurn(tool_calls=calls), FakeTurn(content="done")]),
        run_config=AgentRunConfig(verification_mode="off"),
    )
    try:
        result = await agent.run("write four files")
        entries = agent.session.reader.read_all()
        started = [entry for entry in entries if entry.type == "tool_step_started"]
        finished = [entry for entry in entries if entry.type == "tool_step_finished"]
        assert result.tool_steps == agent.session.run_ledger_snapshot()["tool_steps"] == 4
        assert {entry.payload["tool_call_id"] for entry in started} == {call.id for call in calls}
        assert {entry.payload["tool_call_id"] for entry in finished} == {call.id for call in calls}
        for call in calls:
            start_index = next(index for index, entry in enumerate(entries) if entry.type == "tool_step_started" and entry.payload["tool_call_id"] == call.id)
            end_index = next(index for index, entry in enumerate(entries) if entry.type == "tool_step_finished" and entry.payload["tool_call_id"] == call.id)
            assert start_index < end_index
        assert all((tmp_path / f"{index}.txt").read_text() == str(index) for index in range(4))
    finally:
        agent.session.close()


@pytest.mark.asyncio
async def test_final_answer_discloses_unrecovered_web_fetch_permission_failure(tmp_path: Path) -> None:
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("web-1", "web_fetch", {"url": "https://docs.example.com/page"})]),
            FakeTurn(content="Here is the answer without mentioning the failed source."),
        ]
    )

    result = await make_agent(
        tmp_path,
        provider,
        approve=deny_all,
        run_config=AgentRunConfig(verification_mode="off"),
    ).run("research the current documentation")

    assert "Here is the answer" in result.final_text
    assert "## Web research limitations" in result.final_text
    assert "docs.example.com" in result.final_text
    assert "user_denied" in result.final_text
    assert "remain unverified" in result.final_text


@pytest.mark.asyncio
async def test_search_source_grants_are_cleared_at_the_start_of_each_run(tmp_path: Path) -> None:
    config = AgentRunConfig()
    assert config.web_read_grants.issue(url="https://source.example/page", source_id="S1")

    await make_agent(tmp_path, FakeProvider([FakeTurn(content="done")]), run_config=config).run("reply")

    assert not config.web_read_grants.permits("https://source.example/page")


@pytest.mark.asyncio
async def test_verifier_receives_web_failure_evidence_and_final_answer_keeps_disclosure(tmp_path: Path) -> None:
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("web-1", "web_fetch", {"url": "https://docs.example.com/page"})]),
            FakeTurn(content="candidate answer"),
        ],
        verification_turns=[FakeTurn(content='{"status":"complete","reason":"done","final_text":"verifier rewrite","next_action":""}')],
    )

    result = await make_agent(
        tmp_path,
        provider,
        approve=deny_all,
        run_config=AgentRunConfig(verification_mode="always"),
    ).run("research the current documentation")

    assert result.final_text.startswith("verifier rewrite")
    assert "docs.example.com" in result.final_text
    verifier_prompt = provider.verification_requests[0]["messages"][-1]["content"]
    assert "Unrecovered web evidence failures from this run" in verifier_prompt
    assert "source=docs.example.com" in verifier_prompt


@pytest.mark.asyncio
async def test_agent_persists_model_completion_duration(tmp_path: Path) -> None:
    events: list[tuple[str, dict]] = []

    async def capture(event: str, payload: dict) -> None:
        events.append((event, payload))

    provider = FakeProvider([FakeTurn(content="Done.")])
    agent = make_agent(tmp_path, provider, emit=capture)

    await agent.run("respond briefly")

    started = next(index for index, (name, _) in enumerate(events) if name == "model_started")
    completed = next(index for index, (name, _) in enumerate(events) if name == "model_completed")
    payload = events[completed][1]
    assert started < completed
    assert payload["model_call"] == 1
    assert isinstance(payload["duration_ms"], int)
    assert payload["duration_ms"] >= 0
    persisted = [event for event in agent.session.load_runtime_events() if event.event == "model_completed"]
    assert persisted and persisted[0].payload["duration_ms"] == payload["duration_ms"]


@pytest.mark.asyncio
async def test_progress_segments_do_not_create_visible_continuations(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("hello", encoding="utf-8")
    events: list[tuple[str, dict]] = []

    async def capture(event: str, payload: dict) -> None:
        events.append((event, payload))

    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("read-1", "read_file", {"file_path": "README.md"})]),
            FakeTurn(tool_calls=[ToolCall("read-2", "read_file", {"file_path": "README.md"})]),
            FakeTurn(content="Completed after budget continuations."),
        ]
    )
    config = AgentRunConfig(max_model_calls=4, model_call_segment=1, max_auto_budget_continuations=2)

    result = await make_agent(tmp_path, provider, emit=capture, run_config=config).run("inspect README")

    assert result.stop_reason == StopReason.SUCCESS
    continued = [payload for event, payload in events if event == "run_auto_continued"]
    assert not continued
    assert result.usage.main_model_calls == 3
    assert result.usage.budget_continuations is None


@pytest.mark.asyncio
async def test_default_progress_windows_do_not_stop_a_short_run(tmp_path: Path) -> None:
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("bad-1", "unknown_tool", {})]),
            FakeTurn(tool_calls=[ToolCall("bad-2", "unknown_tool", {})]),
        ]
    )
    config = AgentRunConfig(max_model_calls=4, model_call_segment=1, max_auto_budget_continuations=2)
    agent = make_agent(tmp_path, provider, run_config=config)

    result = await agent.run("attempt an unavailable tool")

    assert result.stop_reason == StopReason.SUCCESS


@pytest.mark.asyncio
async def test_continue_resumes_from_durable_active_messages(tmp_path: Path) -> None:
    session = SessionRuntime(tmp_path)
    session.append_message({"role": "user", "content": "Fix pricing"})
    session.append_message({"role": "assistant", "content": "Next, run the focused test."})
    provider = FakeProvider([FakeTurn(content="Resumed and completed.")])

    result = await make_agent(tmp_path, provider, session=session).run("继续")

    assert result.stop_reason == StopReason.SUCCESS
    contents = [str(message.get("content") or "") for message in provider.requests[0]["messages"]]
    assert any("Fix pricing" in content for content in contents)


@pytest.mark.asyncio
async def test_auxiliary_budget_blocks_verification_and_records_completion_event(tmp_path: Path) -> None:
    events: list[str] = []

    async def capture(event: str, _: dict) -> None:
        events.append(event)

    config = AgentRunConfig(max_model_calls=3, max_auxiliary_model_calls=0, verification_mode="always")
    result = await make_agent(tmp_path, FakeProvider([FakeTurn(content="candidate")]), emit=capture, run_config=config).run("verify work")

    assert result.stop_reason == StopReason.BLOCKED
    assert "verification_started" in events
    assert "verification_finished" in events


@pytest.mark.asyncio
async def test_agent_reports_missing_external_read_as_recoverable_tool_error(tmp_path: Path) -> None:
    outside = tmp_path.parent / "claude-code" / "tool-results" / "call_00_fake.txt"
    session = SessionRuntime(tmp_path)
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("bad-read", "read_file", {"file_path": str(outside)})]),
            FakeTurn(content="Recovered from bad path."),
        ]
    )

    result = await make_agent(tmp_path, provider, session=session).run("read spilled result")

    assert result.stop_reason == StopReason.SUCCESS
    assert result.final_text == "Recovered from bad path."
    events = [json.loads(line) for line in session.path.read_text(encoding="utf-8").splitlines()]
    tool_messages = [event["payload"] for event in events if event["type"] == "message" and event["payload"].get("role") == "tool"]
    assert any(message["metadata"].get("error_type") == "path_kind" for message in tool_messages)


@pytest.mark.asyncio
async def test_research_loop_breaker_stops_repeated_bad_artifact_reads(tmp_path: Path) -> None:
    session = SessionRuntime(tmp_path)
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("bad-1", "read_tool_result", {"path": "tool-results/missing-1.txt"})]),
            FakeTurn(tool_calls=[ToolCall("bad-2", "read_tool_result", {"path": "tool-results/missing-2.txt"})]),
            FakeTurn(tool_calls=[ToolCall("bad-3", "read_tool_result", {"path": "tool-results/missing-3.txt"})]),
            FakeTurn(content="Summarized existing evidence with limitations."),
        ]
    )

    result = await make_agent(tmp_path, provider, session=session, run_config=AgentRunConfig(max_model_calls=5)).run("research latest news")

    assert result.final_text == "Summarized existing evidence with limitations."
    tool_messages = [message for message in session.messages() if message.get("role") == "tool"]
    assert tool_messages[-1]["metadata"]["error_type"] == "artifact_path_invalid"


@pytest.mark.asyncio
async def test_research_loop_breaker_stops_repeated_bad_read_artifact_refs(tmp_path: Path) -> None:
    session = SessionRuntime(tmp_path)
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("bad-1", "read_artifact", {"path": "artifacts/missing-1"})]),
            FakeTurn(tool_calls=[ToolCall("bad-2", "read_artifact", {"path": "artifacts/missing-2"})]),
            FakeTurn(tool_calls=[ToolCall("bad-3", "read_artifact", {"path": "artifacts/missing-3"})]),
            FakeTurn(content="Stopped guessing artifact refs and summarized the gap."),
        ]
    )

    result = await make_agent(tmp_path, provider, session=session, run_config=AgentRunConfig(max_model_calls=5)).run("research latest news")

    assert result.final_text == "Stopped guessing artifact refs and summarized the gap."
    tool_messages = [message for message in session.messages() if message.get("role") == "tool"]
    assert tool_messages[-1]["metadata"]["error_type"] == "artifact_path_invalid"


@pytest.mark.asyncio
async def test_research_loop_breaker_stops_web_after_quota_error(tmp_path: Path) -> None:
    session = SessionRuntime(tmp_path)
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("web-1", "web_search", {"query": "Anthropic latest"})]),
            FakeTurn(tool_calls=[ToolCall("web-2", "web_search", {"query": "Anthropic latest again"})]),
            FakeTurn(content="Answered from existing sources and explained Tavily limit."),
        ]
    )
    payload = {"error": "Research request failed", "status": 432, "detail": {"error": "usage limit"}}
    from agentlab.mcp import McpToolInfo
    from tests.conftest import FakeMcpManager

    manager = FakeMcpManager(
        [
            McpToolInfo(
                server="tavily",
                name="tavily_search",
                direct_name="mcp__tavily__tavily_search",
                description="Search",
                input_schema={"type": "object", "properties": {}},
                read_only=True,
                plan_safe=True,
            )
        ],
        call_result={"content": [{"type": "text", "text": json.dumps(payload)}], "structuredContent": payload, "isError": False},
    )
    registry = create_default_registry(tmp_path, mcp_manager=manager)

    result = await make_agent(tmp_path, provider, session=session, registry=registry, run_config=AgentRunConfig(max_model_calls=4)).run("research Anthropic")

    assert result.final_text.startswith("Answered from existing sources and explained Tavily limit.")
    assert "## Web research limitations" in result.final_text
    assert "tavily" in result.final_text
    tool_messages = [message for message in session.messages() if message.get("role") == "tool"]
    assert tool_messages[0]["metadata"]["error_type"] == "web_provider_quota"
    assert tool_messages[1]["metadata"]["error_type"] == "research_loop_breaker_denied"
    assert manager.call_tool_calls == [("tavily", "tavily_search", {"query": "Anthropic latest", "max_results": 8})]


@pytest.mark.asyncio
async def test_verification_mode_always_continues_before_final_answer(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("hello", encoding="utf-8")
    provider = FakeProvider(
        [
            FakeTurn(content="I think this is done."),
            FakeTurn(tool_calls=[ToolCall("read-1", "read_file", {"file_path": "README.md"})]),
            FakeTurn(content="README says hello."),
        ],
        verification_turns=[
            FakeTurn(content='{"status":"continue","reason":"README was not inspected","final_text":"","next_action":"Read README.md before answering."}'),
            FakeTurn(content='{"status":"complete","reason":"README inspected","final_text":"README says hello.","next_action":""}'),
        ],
    )

    result = await make_agent(tmp_path, provider, run_config=AgentRunConfig(verification_mode="always")).run("read README")

    assert result.stop_reason == StopReason.SUCCESS
    assert result.final_text == "README says hello."
    assert result.model_calls == 3
    assert result.verifications == 2
    assert len(provider.verification_requests) == 2
    sent_messages = provider.requests[1]["messages"]
    assert any("Read README.md before answering." in message["content"] for message in sent_messages)


@pytest.mark.asyncio
async def test_unfinished_tasks_block_premature_completion(tmp_path: Path) -> None:
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("task-1", "TaskCreate", {"subject": "Inspect auth"})]),
            FakeTurn(content="done"),
        ],
    )
    config = AgentRunConfig(max_model_calls=2)
    agent = make_agent(tmp_path, provider, run_config=config)
    result = await agent.run("track auth task")

    assert result.stop_reason == StopReason.SUCCESS
    assert result.verifications == 0
    assert not provider.verification_requests
    assert not provider.verification_requests


@pytest.mark.asyncio
async def test_completed_run_tasks_do_not_trigger_verification(tmp_path: Path) -> None:
    session = SessionRuntime(tmp_path)
    task = session.tasks.create(subject="Inspect auth")
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("task-1", "TaskUpdate", {"taskId": task.id, "status": "completed"})]),
            FakeTurn(content="auth inspected"),
        ],
        verification_turns=[
            FakeTurn(content='{"status":"complete","reason":"task completed","final_text":"auth inspected","next_action":""}'),
        ],
    )

    result = await make_agent(tmp_path, provider, session=session).run("track auth task")

    assert result.stop_reason == StopReason.SUCCESS
    assert result.final_text == "auth inspected"
    assert result.verifications == 0
    assert not provider.verification_requests


@pytest.mark.asyncio
async def test_verification_mode_off_skips_verifier_after_completed_tasks(tmp_path: Path) -> None:
    session = SessionRuntime(tmp_path)
    task = session.tasks.create(subject="Inspect auth")
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("task-1", "TaskUpdate", {"taskId": task.id, "status": "completed"})]),
            FakeTurn(content="auth inspected"),
        ],
        verification_turns=[
            FakeTurn(content='{"status":"blocked","reason":"should not run","final_text":"no","next_action":""}'),
        ],
    )

    result = await make_agent(tmp_path, provider, run_config=AgentRunConfig(verification_mode="off"), session=session).run("track auth task")

    assert result.stop_reason == StopReason.SUCCESS
    assert result.final_text == "auth inspected"
    assert result.verifications == 0
    assert not provider.verification_requests


def test_verification_gate_ignores_task_states(tmp_path: Path) -> None:
    from agentlab.core.verification import VerificationGate

    session = SessionRuntime(tmp_path)
    gate = VerificationGate(session=session)
    task = session.tasks.create(subject="Active")
    session.tasks.update(task.id, status="in_progress")

    decision = gate.decide(mode="auto", run_id="run-1", has_verifier_continuation=False)

    assert decision.action == "finish"
    assert decision.reason == "no_durable_objective"

    session.tasks.update(task.id, status="completed")
    decision = gate.decide(mode="auto", run_id="run-1", has_verifier_continuation=False)

    assert decision.reason == "no_durable_objective"

    plan = session.enter_plan_mode()
    session.plans.write(plan.slug, "## Goal\nDo it\n## Done When\nDone")
    session.review_plan(approved=True)
    decision = gate.decide(mode="auto", run_id="run-1", has_verifier_continuation=False)

    assert decision.action == "verify"
    assert decision.reason == "active_approved_plan"


@pytest.mark.asyncio
async def test_model_budget_pauses_with_resume_state(tmp_path: Path) -> None:
    provider = FakeProvider(
        [
            FakeTurn(content="not done yet"),
            FakeTurn(content="## 已完成\n- 已尝试推进任务。\n\n## 已拿到\n- 候选回答：not done yet。\n\n## 未确认\n- 任务尚未验收。\n\n## 下一步\n- Run the next verification step."),
        ],
        verification_turns=[FakeTurn(content='{"status":"continue","reason":"needs more work","final_text":"","next_action":"Run the next verification step."}')],
    )
    agent = make_agent(tmp_path, provider, run_config=AgentRunConfig(max_model_calls=2, verification_mode="always"))

    result = await agent.run("do a longer task")

    assert result.stop_reason == StopReason.SUCCESS


@pytest.mark.asyncio
async def test_tool_budget_pauses_and_cancels_whole_batch(tmp_path: Path) -> None:
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("read-1", "read_file", {"file_path": "a.txt"}), ToolCall("read-2", "read_file", {"file_path": "b.txt"})]),
            FakeTurn(content="## 已完成\n- 已取消超预算工具批次。\n\n## 已拿到\n- 两个 read_file 请求尚未执行。\n\n## 未确认\n- 文件内容未读取。\n\n## 下一步\n- 缩小下一步。"),
        ]
    )
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    (tmp_path / "b.txt").write_text("b", encoding="utf-8")
    agent = make_agent(tmp_path, provider, run_config=AgentRunConfig(max_model_calls=2, max_tool_steps=1))

    result = await agent.run("read both files")

    assert result.stop_reason == StopReason.PAUSED_TOOL_BUDGET
    assert "explicit tool-step budget exhausted" in result.final_text
    tool_messages = [event.payload for event in agent.session.load() if event.type == "message" and event.payload.get("role") == "tool"]
    assert len(tool_messages) == 2
    assert all("status=cancelled" in message["content"] for message in tool_messages)
    assert len(provider.requests) == 1


@pytest.mark.asyncio
async def test_budget_summary_fallback_does_not_call_provider(tmp_path: Path) -> None:
    provider = FakeProvider(
        [FakeTurn(content="not done yet")],
        verification_turns=[FakeTurn(content='{"status":"continue","reason":"needs more work","final_text":"","next_action":"Run the next step."}')],
    )
    agent = make_agent(tmp_path, provider, run_config=AgentRunConfig(max_model_calls=1, verification_mode="always"))

    result = await agent.run("do a longer task")

    assert result.stop_reason == StopReason.PAUSED_MODEL_BUDGET
    assert "explicit model-turn budget exhausted" in result.final_text
    assert len(provider.requests) == 1
    assert result.stop_reason != StopReason.ERROR


@pytest.mark.asyncio
async def test_request_cancel_emits_run_cancelled_and_stops(tmp_path: Path) -> None:
    class HangingProvider(FakeProvider):
        async def stream(self, messages, tools, model, run_config=None):
            self.requests.append({"messages": messages, "tools": tools, "model": model, "stream": True})
            yield ProviderEvent("content_delta", content="working")
            await asyncio.Event().wait()

    provider = HangingProvider([FakeTurn(content="cancel me")])
    events: list[tuple[str, dict]] = []

    async def capture_event(event_type: str, payload: dict) -> None:
        events.append((event_type, payload))

    agent = make_agent(
        tmp_path,
        provider,
        run_config=AgentRunConfig(max_model_calls=2),
        emit=capture_event,
    )
    task = asyncio.create_task(agent.run("stop"))
    await asyncio.sleep(0)
    agent.request_cancel()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert any(event_type == "run_cancelled" for event_type, _ in events)
    assert len(provider.requests) == 1
    cancelled = [
        message
        for message in agent.session.messages()
        if message.get("role") == "assistant" and message.get("metadata", {}).get("stop_reason") == "cancelled"
    ]
    assert cancelled[-1]["content"] == "working"
    assert cancelled[-1]["metadata"]["partial"] is True


@pytest.mark.asyncio
async def test_run_keeps_display_text_out_of_model_prompt(tmp_path: Path) -> None:
    provider = FakeProvider([FakeTurn(content="done")])
    session = SessionRuntime(tmp_path)
    emitted: list[tuple[str, dict]] = []

    async def capture(event: str, payload: dict) -> None:
        emitted.append((event, payload))

    result = await make_agent(tmp_path, provider, session=session, emit=capture).run(
        "inspect README\n\n<workspace_file path=\"README.md\">body</workspace_file>",
        display_text="inspect @README.md",
    )

    assert result.final_text == "done"
    sent_users = [message for message in provider.requests[0]["messages"] if message.get("role") == "user"]
    assert sent_users[-1]["content"].endswith("</workspace_file>")
    assert next(payload for event, payload in emitted if event == "run_started")["user_text"] == "inspect @README.md"
    stored_user = [event.payload for event in session.load() if event.type == "message" and event.payload.get("role") == "user"][-1]
    assert stored_user["metadata"]["display_text"] == "inspect @README.md"


@pytest.mark.asyncio
async def test_steer_is_injected_at_next_model_boundary(tmp_path: Path) -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    class GatedProvider(FakeProvider):
        async def stream(self, messages, tools, model, run_config=None):
            self.requests.append({"messages": messages, "tools": tools, "model": model, "stream": True})
            turn = self.turns.pop(0)
            if len(self.requests) == 1:
                started.set()
                await release.wait()
            yield ProviderEvent("message_done", content=turn.content, tool_calls=turn.tool_calls or [])

    provider = GatedProvider([FakeTurn(content="first answer"), FakeTurn(content="revised answer")])
    session = SessionRuntime(tmp_path)
    agent = make_agent(tmp_path, provider, session=session)

    run_task = asyncio.create_task(agent.run("initial request"))
    await started.wait()
    assert agent.request_steer("also inspect tests", "also inspect tests in detail")
    release.set()
    result = await run_task

    assert result.final_text == "revised answer"
    assert result.model_calls == 2
    second_users = [message for message in provider.requests[1]["messages"] if message.get("role") == "user"]
    assert second_users[-1]["content"] == "also inspect tests in detail"
    assert second_users[-1]["metadata"]["display_text"] == "also inspect tests"
    assert session.pending_steers() == []
    steer_statuses = [event.payload["status"] for event in session.load() if event.type == "steer_event"]
    assert steer_statuses == ["queued", "drained"]


@pytest.mark.asyncio
async def test_budget_exhaustion_keeps_unconsumed_steer_for_next_run(tmp_path: Path) -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    class GatedProvider(FakeProvider):
        async def stream(self, messages, tools, model, run_config=None):
            self.requests.append({"messages": messages, "tools": tools, "model": model, "stream": True})
            started.set()
            await release.wait()
            yield ProviderEvent("message_done", content="budget summary")

    provider = GatedProvider([FakeTurn(content="budget summary")])
    session = SessionRuntime(tmp_path)
    agent = make_agent(
        tmp_path,
        provider,
        session=session,
        run_config=AgentRunConfig(max_model_calls=1),
    )

    run_task = asyncio.create_task(agent.run("long task"))
    await started.wait()
    assert agent.request_steer("continue with tests")
    release.set()
    result = await run_task

    assert result.stop_reason == StopReason.PAUSED_MODEL_BUDGET
    assert [item["display_text"] for item in session.pending_steers()] == ["continue with tests"]


@pytest.mark.asyncio
async def test_pending_steer_drains_after_pre_model_compaction(tmp_path: Path) -> None:
    provider = FakeProvider([FakeTurn(content="handoff summary"), FakeTurn(content="done")])
    session = SessionRuntime(tmp_path)
    session.append_message({"role": "user", "content": "old " * 800})
    session.append_message({"role": "assistant", "content": "old handled"})
    session.append_steer_event(
        {
            "run_id": "previous-run",
            "display_text": "new guidance",
            "model_text": "new guidance for the model",
        }
    )
    emitted: list[str] = []

    async def capture(event: str, _: dict) -> None:
        emitted.append(event)

    agent = make_agent(
        tmp_path,
        provider,
        session=session,
        emit=capture,
        run_config=AgentRunConfig(context_window_chars=120, compact_trigger_ratio=0.1),
    )

    await agent.run("current request")

    assert emitted.index("context_compacted") < emitted.index("steer_drained") < emitted.index("model_context_prepared")
    users = [message for message in provider.requests[1]["messages"] if message.get("role") == "user"]
    assert users[-1]["content"] == "new guidance for the model"


@pytest.mark.asyncio
async def test_request_cancel_during_tool_records_cancelled_result_without_workspace_write(tmp_path: Path) -> None:

    class SlowWriteArgs(BaseModel):
        file_path: str
        content: str

    class SlowWriteTool(Tool[SlowWriteArgs]):
        name = "write_file"
        description = "Slow write test tool."
        args_model = SlowWriteArgs

        def __init__(self) -> None:
            self.started = asyncio.Event()

        async def run(self, args: SlowWriteArgs, ctx: ToolExecutionContext) -> ToolResult:
            self.started.set()
            while not ctx.is_cancelled():
                await asyncio.sleep(0.01)
            return ToolResult(ToolStatus.CANCELLED, "cancelled by test", {"error_type": "cancelled"})

    slow_write = SlowWriteTool()
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("call-1", "write_file", {"file_path": "hello.py", "content": "x"})]),
            FakeTurn(content="should not run"),
        ]
    )
    events: list[tuple[str, dict]] = []

    async def capture_event(event_type: str, payload: dict) -> None:
        events.append((event_type, payload))

    agent = make_agent(
        tmp_path,
        provider,
        registry=ToolRegistry([slow_write]),
        mode=PermissionMode.AUTO,
        run_config=AgentRunConfig(max_model_calls=3),
        emit=capture_event,
    )
    task = asyncio.create_task(agent.run("write slowly"))
    await slow_write.started.wait()
    agent.request_cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert len(provider.requests) == 1
    assert any(event_type == "run_cancelled" for event_type, _ in events)
    tool_messages = [event.payload for event in agent.session.load() if event.type == "message" and event.payload.get("role") == "tool"]
    assert any("status=cancelled" in message["content"] for message in tool_messages)
    assert not any(event_type == "sandbox_started" for event_type, _ in events)
    assert not (tmp_path / "hello.py").exists()


@pytest.mark.asyncio
async def test_run_verifier_needs_input_pauses(tmp_path: Path) -> None:
    provider = FakeProvider(
        [FakeTurn(content="I need a decision.")],
        verification_turns=[
            FakeTurn(content='{"status":"needs_input","reason":"missing target branch","final_text":"Which branch should I use?","next_action":""}')
        ],
    )

    result = await make_agent(tmp_path, provider, run_config=AgentRunConfig(verification_mode="always")).run("update branch-specific config")

    assert result.stop_reason == StopReason.NEEDS_INPUT
    assert result.final_text == "Which branch should I use?"


@pytest.mark.asyncio
async def test_run_verifier_blocked_pauses(tmp_path: Path) -> None:
    provider = FakeProvider(
        [FakeTurn(content="cannot continue")],
        verification_turns=[
            FakeTurn(content='{"status":"blocked","reason":"dependency missing","final_text":"Blocked because dependency is missing.","next_action":""}')
        ],
    )

    result = await make_agent(tmp_path, provider, run_config=AgentRunConfig(verification_mode="always")).run("run missing dependency")

    assert result.stop_reason == StopReason.BLOCKED
    assert result.final_text == "Blocked because dependency is missing."


@pytest.mark.asyncio
async def test_run_verifier_invalid_json_falls_back_to_complete_without_tasks(tmp_path: Path) -> None:
    provider = FakeProvider([FakeTurn(content="plain answer")], verification_turns=[FakeTurn(content="not json")])

    result = await make_agent(tmp_path, provider, run_config=AgentRunConfig(verification_mode="always")).run("answer plainly")

    assert result.stop_reason == StopReason.SUCCESS
    assert result.final_text == "plain answer"


@pytest.mark.asyncio
async def test_run_verifier_invalid_json_continues_with_unfinished_tasks(tmp_path: Path) -> None:
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("task-1", "TaskCreate", {"subject": "Inspect auth"})]),
            FakeTurn(content="done"),
        ],
    )
    agent = make_agent(tmp_path, provider, run_config=AgentRunConfig(max_model_calls=2))

    result = await agent.run("track auth task")

    assert result.stop_reason == StopReason.SUCCESS
    assert result.verifications == 0
    assert not provider.verification_requests


@pytest.mark.asyncio
async def test_default_write_runs_without_approval(tmp_path: Path) -> None:
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("call-1", "write_file", {"file_path": "hello.py", "content": "print('hi')"})]),
            FakeTurn(content="wrote it"),
        ]
    )
    result = await make_agent(tmp_path, provider, approve=deny_all).run("create hello.py")
    assert result.final_text == "wrote it"
    assert (tmp_path / "hello.py").exists()
    assert (tmp_path / "hello.py").read_text(encoding="utf-8") == "print('hi')"


@pytest.mark.asyncio
async def test_plan_mode_exposes_only_read_tools_and_blocks_write(tmp_path: Path) -> None:
    async def review(_: dict) -> PlanReviewResult:
        return PlanReviewResult(decision=PlanDecision.APPROVE_DEFAULT)

    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("call-1", "write_file", {"file_path": "hello.py", "content": "print('hi')"})]),
            FakeTurn(tool_calls=[ToolCall("plan-1", "ExitPlanMode", {})]),
        ]
    )
    await make_agent(tmp_path, provider, mode=PermissionMode.PLAN, review_plan=review).run("make file")
    exposed = {schema["function"]["name"] for schema in provider.requests[0]["tools"]}
    assert {"Read", "Glob", "Grep", "Write", "Edit", "NotebookEdit", "ExitPlanMode", "TaskList", "TaskGet"} <= exposed
    assert not (tmp_path / "hello.py").exists()


@pytest.mark.asyncio
async def test_plan_mode_question_result_is_returned_to_model(tmp_path: Path) -> None:
    async def answer(payload: dict) -> dict:
        first = payload["questions"][0]
        label = first["options"][1]["label"]
        return {"questions": [{"question": first["question"], "selected": [label], "answer": label}]}

    async def review(_: dict) -> PlanReviewResult:
        return PlanReviewResult(decision=PlanDecision.APPROVE_DEFAULT)

    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("ask-1", "AskUserQuestion", {"questions": [{"question": "Which path?", "options": [{"label": "A"}, {"label": "B"}]}]})]),
            FakeTurn(tool_calls=[ToolCall("plan-1", "ExitPlanMode", {})]),
        ]
    )
    agent = make_agent(tmp_path, provider, mode=PermissionMode.PLAN, request_user_input=answer, review_plan=review)
    plan = agent.session.latest_plan()
    agent.session.plans.write(plan.slug, "## Goal\nUse B\n## Validation\nNone\n## Done When\nApproved")
    result = await agent.run("plan")
    assert result.stop_reason == StopReason.SUCCESS
    tool_messages = [message for message in provider.requests[1]["messages"] if message.get("role") == "tool"]
    assert any("B" in message["content"] for message in tool_messages)


@pytest.mark.asyncio
async def test_plan_mode_continue_planning_records_feedback(tmp_path: Path) -> None:
    async def review(_: dict) -> PlanReviewResult:
        return PlanReviewResult(decision=PlanDecision.CONTINUE_PLANNING, feedback="focus tests")

    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("plan-1", "ExitPlanMode", {})]),
            FakeTurn(content="revised"),
        ]
    )
    agent = make_agent(tmp_path, provider, mode=PermissionMode.PLAN, review_plan=review)
    draft = agent.session.latest_plan()
    agent.session.plans.write(draft.slug, "Do it")
    await agent.run("plan task")
    latest = agent.session.latest_plan()
    assert latest is not None
    assert latest.status == "rejected"
    assert latest.feedback == "focus tests"
    assert agent.permission_mode == PermissionMode.PLAN


@pytest.mark.asyncio
async def test_plan_approval_switches_mode_and_allows_same_run_write(tmp_path: Path) -> None:
    init_git_repo(tmp_path)

    async def review(_: dict) -> PlanReviewResult:
        return PlanReviewResult(decision=PlanDecision.APPROVE_AUTO)

    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("plan-1", "ExitPlanMode", {})]),
            FakeTurn(tool_calls=[ToolCall("write-1", "write_file", {"file_path": "hello.py", "content": "x"})]),
            FakeTurn(content="done"),
        ],
        verification_turns=[FakeTurn(content='{"status":"complete","reason":"approved plan completed","final_text":"done","next_action":""}')],
    )
    agent = make_agent(tmp_path, provider, mode=PermissionMode.PLAN, review_plan=review)
    draft = agent.session.latest_plan()
    agent.session.plans.write(draft.slug, "# Plan\n\nWrite file")
    result = await agent.run("plan then write")
    assert result.final_text == "done"
    assert agent.permission_mode == PermissionMode.AUTO
    assert (tmp_path / "hello.py").read_text(encoding="utf-8") == "x"
    assert agent.session.latest_plan() is not None
    assert agent.session.latest_plan().status == "approved"
    assert result.verifications == 1
    assert provider.verification_requests


@pytest.mark.asyncio
async def test_canonical_file_tools_can_prepare_and_review_exact_active_plan(tmp_path: Path) -> None:
    async def review(_: dict) -> PlanReviewResult:
        return PlanReviewResult(decision=PlanDecision.APPROVE_DEFAULT)

    provider = FakeProvider([])
    agent = make_agent(tmp_path, provider, mode=PermissionMode.PLAN, review_plan=review)
    plan_path = Path(agent.run_config.plan_write_path)
    neighbor = plan_path.with_name("unrelated-plan.md")
    provider.turns = [
        FakeTurn(tool_calls=[ToolCall("denied", "Write", {"file_path": str(neighbor), "content": "bad"})]),
        FakeTurn(tool_calls=[ToolCall("write", "Write", {"file_path": str(plan_path), "content": "# Plan\n\nInspect code"})]),
        FakeTurn(tool_calls=[ToolCall("read", "Read", {"file_path": str(plan_path)})]),
        FakeTurn(tool_calls=[ToolCall("edit", "Edit", {"file_path": str(plan_path), "old_string": "Inspect code", "new_string": "Inspect code and run tests"})]),
        FakeTurn(tool_calls=[ToolCall("review", "ExitPlanMode", {})]),
        FakeTurn(content="Plan approved."),
    ]

    result = await agent.run("prepare a plan")

    assert result.stop_reason == StopReason.SUCCESS
    assert not neighbor.exists()
    assert agent.session.latest_plan().markdown == "# Plan\n\nInspect code and run tests"
    plan_events = [event for event in agent.session.load_runtime_events() if event.event in {"plan_proposed", "plan_reviewed"}]
    assert {event.event for event in plan_events} == {"plan_proposed", "plan_reviewed"}
    assert all(event.run_id in result.run_ids for event in plan_events)
    tool_events = [event for event in agent.session.load_runtime_events() if event.event == "tool_finished"]
    assert [event.payload["status"] for event in tool_events] == ["denied", "ok", "ok", "ok", "ok"]


@pytest.mark.asyncio
async def test_approved_plan_full_markdown_is_injected_after_approval(tmp_path: Path) -> None:
    marker = "VALIDATION_MARKER_AT_END"
    markdown = "\n".join(
        [
            "## Goal",
            "Write file",
            "x" * 2500,
            "## Validation",
            marker,
            "## Done When",
            "The marker is visible to the agent.",
        ]
    )

    async def review(_: dict) -> PlanReviewResult:
        return PlanReviewResult(decision=PlanDecision.APPROVE_DEFAULT)

    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("plan-1", "ExitPlanMode", {})]),
            FakeTurn(content="done"),
        ],
        verification_turns=[FakeTurn(content='{"status":"complete","reason":"plan satisfied","final_text":"done","next_action":""}')],
    )
    agent = make_agent(tmp_path, provider, mode=PermissionMode.PLAN, review_plan=review)
    draft = agent.session.latest_plan()
    agent.session.plans.write(draft.slug, markdown)
    await agent.run("plan")

    second_messages = provider.requests[1]["messages"]
    assert marker in "\n".join(str(message.get("content", "")) for message in second_messages)


@pytest.mark.asyncio
async def test_active_approved_plan_from_previous_run_triggers_verifier(tmp_path: Path) -> None:
    session = SessionRuntime(tmp_path)
    plan = session.enter_plan_mode()
    session.plans.write(plan.slug, "## Goal\nDo it\n## Validation\npytest\n## Done When\nTests pass")
    session.review_plan(approved=True)
    provider = FakeProvider(
        [FakeTurn(content="done")],
        verification_turns=[FakeTurn(content='{"status":"complete","reason":"approved plan satisfied","final_text":"done","next_action":""}')],
    )

    result = await make_agent(tmp_path, provider, session=session).run("continue")

    assert result.verifications == 1
    assert provider.verification_requests
    assert session.latest_plan() is not None
    assert session.latest_plan().status == "approved"


@pytest.mark.asyncio
async def test_plan_mode_plain_final_finishes_without_submitting_plan(tmp_path: Path) -> None:
    events: list[str] = []

    async def emit(event: str, _: dict) -> None:
        events.append(event)

    provider = FakeProvider([FakeTurn(content="Here is a plan but I am not submitting it yet.")])
    agent = make_agent(tmp_path, provider, mode=PermissionMode.PLAN, emit=emit)
    draft = agent.session.latest_plan()
    agent.session.plans.write(draft.slug, "## Goal\nDo it\n## Validation\nNone\n## Done When\nApproved")
    result = await agent.run("plan")

    assert result.final_text == "Here is a plan but I am not submitting it yet."
    assert len(provider.requests) == 1
    assert "run_continued" not in events
    assert agent.session.latest_plan().status == "entered"


def test_user_direct_shell_snapshot_over_budget_still_requires_review(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agentlab.workspace.mutations import FileMutationError

    def over_budget(*_: object, **__: object) -> None:
        raise FileMutationError("snapshot too large", error_type="snapshot_budget")

    monkeypatch.setattr("agentlab.shell.policy.resolve_shell_backend", lambda _: ("seatbelt", True))
    monkeypatch.setattr("agentlab.workspace.mutations.snapshot_write_roots", over_budget)
    agent = make_agent(tmp_path, FakeProvider([]))

    _step, decision, outcome = agent.executor.plan(
        "direct-shell",
        ToolCall("shell-call-test", "Bash", {"command": "touch generated.txt"}),
        user_direct_shell=True,
    )

    assert decision == PermissionDecision.ASK
    assert outcome.metadata["requires_non_rewindable_approval"] is True


@pytest.mark.asyncio
async def test_execution_mode_can_AskUserQuestion_during_active_plan(tmp_path: Path) -> None:
    session = SessionRuntime(tmp_path)
    plan = session.enter_plan_mode()
    session.plans.write(plan.slug, "## Goal\nChoose path\n## Validation\nUse the selected path\n## Done When\nThe selected path is reported")
    session.review_plan(approved=True)

    async def answer(payload: dict) -> dict:
        first = payload["questions"][0]
        label = first["options"][1]["label"]
        return {"questions": [{"question": first["question"], "selected": [label], "answer": label}]}

    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("ask-1", "AskUserQuestion", {"questions": [{"question": "Which path?", "options": [{"label": "A"}, {"label": "B"}]}]})]),
            FakeTurn(content="Using B."),
        ],
        verification_turns=[FakeTurn(content='{"status":"complete","reason":"approved plan satisfied","final_text":"Using B.","next_action":""}')],
    )

    result = await make_agent(tmp_path, provider, session=session, request_user_input=answer).run("continue")

    exposed = {schema["function"]["name"] for schema in provider.requests[0]["tools"]}
    assert "AskUserQuestion" in exposed
    assert "ExitPlanMode" not in exposed
    assert result.final_text == "Using B."
    assert any("B" in str(message.get("content", "")) for message in provider.requests[1]["messages"])


@pytest.mark.asyncio
async def test_accept_edits_writes_and_records_transaction(tmp_path: Path) -> None:
    init_git_repo(tmp_path)
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("call-1", "write_file", {"file_path": "hello.py", "content": "print('hi')"})]),
            FakeTurn(content="done"),
        ]
    )
    agent = make_agent(tmp_path, provider, mode=PermissionMode.AUTO)
    await agent.run("create hello.py")
    assert (tmp_path / "hello.py").read_text(encoding="utf-8") == "print('hi')"
    transaction = agent.session.latest_apply_transaction()
    assert transaction is not None
    assert transaction.files[0].path == "hello.py"
    assert len(provider.requests) == 2
    assert not [event for event in agent.session.load_runtime_events() if event.event == "permission_requested"]
    assert not [event for event in agent.session.load() if event.type == "security_event" and event.payload.get("event") == "auto_review_result"]


@pytest.mark.asyncio
async def test_auto_shell_workflow_does_not_review_search_edit_test_or_noop_cwd_git(tmp_path: Path) -> None:
    init_git_repo(tmp_path)
    (tmp_path / "README.md").write_text("AgentLab shell workflow\n", encoding="utf-8")
    approvals = 0

    async def approve_should_not_run(*_: object) -> ApprovalDecision:
        nonlocal approvals
        approvals += 1
        return ApprovalDecision.approve()

    provider = FakeProvider(
        [
            FakeTurn(
                tool_calls=[
                    ToolCall("search-1", "Bash", {"command": "rg AgentLab README.md"}),
                    ToolCall("test-1", "Bash", {"command": "pytest -q"}),
                    ToolCall("git-1", "Bash", {"command": f"cd {tmp_path} && git status --short"}),
                    ToolCall("write-1", "write_file", {"file_path": "generated.txt", "content": "created\n"}),
                ]
            ),
            FakeTurn(content="done"),
        ]
    )
    agent = make_agent(tmp_path, provider, mode=PermissionMode.AUTO, approve=approve_should_not_run)

    result = await agent.run("search, update a file, run tests, and inspect Git status")

    assert result.final_text == "done"
    assert approvals == 0
    assert (tmp_path / "generated.txt").read_text(encoding="utf-8") == "created\n"
    assert not [event for event in agent.session.load_runtime_events() if event.event == "permission_requested"]
    assert not [event for event in agent.session.load() if event.type == "security_event" and event.payload.get("event") == "auto_review_result"]
    assert not [event for event in agent.session.load() if event.type == "shell_sandbox_retry"]


@pytest.mark.asyncio
async def test_apply_patch_uses_read_baseline_and_apply_transaction(tmp_path: Path) -> None:
    target = tmp_path / "hello.py"
    target.write_text("old one\nold two\n", encoding="utf-8")
    init_git_repo(tmp_path)
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("read-1", "read_file", {"file_path": "hello.py"})]),
            FakeTurn(
                tool_calls=[
                    ToolCall(
                        "patch-1",
                        "apply_patch",
                        {
                            "patch": "*** Begin Patch\n*** Update File: hello.py\n@@\n-old one\n+new one\n old two\n@@\n-old two\n+new two\n*** End Patch",
                        },
                    )
                ]
            ),
            FakeTurn(content="done"),
        ]
    )
    agent = make_agent(tmp_path, provider, mode=PermissionMode.AUTO)

    await agent.run("patch edit hello.py")

    assert target.read_text(encoding="utf-8") == "new one\nnew two\n"
    transaction = agent.session.latest_apply_transaction()
    assert transaction is not None
    assert transaction.files[0].path == "hello.py"


@pytest.mark.asyncio
async def test_write_in_non_git_repo_commits_transaction(tmp_path: Path) -> None:
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("call-1", "write_file", {"file_path": "hello.py", "content": "x"})]),
            FakeTurn(content="done"),
        ]
    )
    agent = make_agent(tmp_path, provider, mode=PermissionMode.AUTO)

    await agent.run("create hello.py")

    assert (tmp_path / "hello.py").read_text(encoding="utf-8") == "x"
    assert agent.session.latest_apply_transaction() is not None


@pytest.mark.asyncio
async def test_write_in_git_repo_without_head_uses_normal_transaction(tmp_path: Path) -> None:
    import subprocess

    subprocess.run(["git", "init"], cwd=tmp_path, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("call-1", "write_file", {"file_path": "hello.py", "content": "x"})]),
            FakeTurn(content="done"),
        ]
    )
    agent = make_agent(tmp_path, provider, mode=PermissionMode.AUTO)

    await agent.run("create hello.py")

    assert (tmp_path / "hello.py").read_text(encoding="utf-8") == "x"
    assert agent.session.latest_apply_transaction() is not None
    tool_messages = [event.payload for event in agent.session.load() if event.type == "message" and event.payload.get("role") == "tool"]
    assert all(not message["metadata"].get("worktree_sandbox_degraded") for message in tool_messages)


@pytest.mark.asyncio
async def test_shell_in_git_repo_without_head_uses_os_sandbox(tmp_path: Path) -> None:
    import subprocess

    subprocess.run(["git", "init"], cwd=tmp_path, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("read-0", "read_file", {"file_path": "hello.py"})]),
            FakeTurn(
                tool_calls=[
                    ToolCall(
                        "call-1",
                        "Bash",
                        {
                            "command": "pwd | cat",
                        },
                    )
                ]
            ),
            FakeTurn(content="done"),
        ]
    )
    agent = make_agent(tmp_path, provider, mode=PermissionMode.DEFAULT, approve=approve_all)

    await agent.run("run pwd")

    tool_messages = [event.payload for event in agent.session.load() if event.type == "message" and event.payload.get("role") == "tool"]
    assert all(not message["metadata"].get("worktree_sandbox_degraded") for message in tool_messages)
    assert any(str(tmp_path) in message["content"] for message in tool_messages)


@pytest.mark.asyncio
async def test_default_mode_tool_approval_commits_without_final_sandbox_review(tmp_path: Path) -> None:
    init_git_repo(tmp_path)
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("call-1", "write_file", {"file_path": "hello.py", "content": "x"})]),
            FakeTurn(content="done"),
        ]
    )
    agent = make_agent(tmp_path, provider, mode=PermissionMode.DEFAULT, approve=approve_all, review_sandbox=deny_sandbox)

    result = await agent.run("create hello.py")

    assert result.final_text == "done"
    assert (tmp_path / "hello.py").read_text(encoding="utf-8") == "x"
    assert agent.session.latest_apply_transaction() is not None


@pytest.mark.asyncio
async def test_undo_latest_apply_transaction_restores_prior_state(tmp_path: Path) -> None:
    target = tmp_path / "hello.py"
    target.write_text("before", encoding="utf-8")
    init_git_repo(tmp_path)
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("read-1", "read_file", {"file_path": "hello.py"})]),
            FakeTurn(tool_calls=[ToolCall("call-1", "edit_file", {"file_path": "hello.py", "old_string": "before", "new_string": "after"})]),
            FakeTurn(content="done"),
        ]
    )
    agent = make_agent(tmp_path, provider, mode=PermissionMode.AUTO)

    await agent.run("edit hello.py")
    transaction = agent.session.latest_apply_transaction()
    assert transaction is not None
    assert target.read_text(encoding="utf-8") == "after"

    agent.session.undo_apply_transaction(transaction.transaction_id)
    assert target.read_text(encoding="utf-8") == "before"


@pytest.mark.asyncio
async def test_undo_refuses_when_after_hash_changed(tmp_path: Path) -> None:
    target = tmp_path / "hello.py"
    target.write_text("before", encoding="utf-8")
    init_git_repo(tmp_path)
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("read-1", "read_file", {"file_path": "hello.py"})]),
            FakeTurn(tool_calls=[ToolCall("call-1", "edit_file", {"file_path": "hello.py", "old_string": "before", "new_string": "after"})]),
            FakeTurn(content="done"),
        ]
    )
    agent = make_agent(tmp_path, provider, mode=PermissionMode.AUTO)

    await agent.run("edit hello.py")
    transaction = agent.session.latest_apply_transaction()
    assert transaction is not None
    target.write_text("user changed later", encoding="utf-8")

    with pytest.raises(RuntimeError, match="file changed after apply"):
        agent.session.undo_apply_transaction(transaction.transaction_id)
    assert target.read_text(encoding="utf-8") == "user changed later"


@pytest.mark.asyncio
async def test_dirty_unrelated_file_allows_sandbox_apply(tmp_path: Path) -> None:
    init_git_repo(tmp_path)
    (tmp_path / "dirty.txt").write_text("user dirty", encoding="utf-8")
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("call-1", "write_file", {"file_path": "hello.py", "content": "x"})]),
            FakeTurn(content="done"),
        ]
    )
    agent = make_agent(tmp_path, provider, mode=PermissionMode.AUTO)

    await agent.run("create hello.py")

    assert (tmp_path / "hello.py").read_text(encoding="utf-8") == "x"
    assert (tmp_path / "dirty.txt").read_text(encoding="utf-8") == "user dirty"


@pytest.mark.asyncio
async def test_unread_existing_target_refuses_before_tool_execution(tmp_path: Path) -> None:
    target = tmp_path / "hello.py"
    target.write_text("clean", encoding="utf-8")
    init_git_repo(tmp_path)
    target.write_text("dirty", encoding="utf-8")
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("call-1", "write_file", {"file_path": "hello.py", "content": "x"})]),
            FakeTurn(content="done"),
        ]
    )
    agent = make_agent(tmp_path, provider, mode=PermissionMode.AUTO)

    await agent.run("create hello.py")

    assert target.read_text(encoding="utf-8") == "dirty"
    tool_messages = [event.payload for event in agent.session.load() if event.type == "message" and event.payload.get("role") == "tool"]
    assert any(message["metadata"].get("error_type") == "file_not_read" for message in tool_messages)


@pytest.mark.asyncio
async def test_prepared_write_refuses_when_workspace_changes_before_apply(tmp_path: Path) -> None:
    (tmp_path / "main.txt").write_text("base", encoding="utf-8")
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("read-1", "read_file", {"file_path": "main.txt"})]),
            # Bash mutates the file after the read caches its content.
            FakeTurn(tool_calls=[ToolCall("shell-1", "Bash", {"command": "printf 'user changed' > main.txt"})]),
            FakeTurn(tool_calls=[ToolCall("write-1", "write_file", {"file_path": "main.txt", "content": "agent"})]),
            FakeTurn(content="done"),
        ]
    )
    agent = make_agent(tmp_path, provider, mode=PermissionMode.DEFAULT, approve=approve_all)

    await agent.run("change through file tool")

    assert (tmp_path / "main.txt").read_text(encoding="utf-8") == "user changed"
    tool_messages = [event.payload for event in agent.session.load() if event.type == "message" and event.payload.get("role") == "tool"]
    assert any(message["metadata"].get("error_type") == "stale_file" for message in tool_messages)


@pytest.mark.asyncio
async def test_bash_without_write_paths_records_workspace_transaction_and_allows_reads(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("hello", encoding="utf-8")
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("shell-1", "Bash", {"command": "printf x > x.txt"})]),
            FakeTurn(tool_calls=[ToolCall("shell-2", "Bash", {"command": "wc -l README.md"})]),
            FakeTurn(tool_calls=[ToolCall("read-1", "read_file", {"file_path": "README.md"})]),
            FakeTurn(content="done"),
        ]
    )
    agent = make_agent(tmp_path, provider, mode=PermissionMode.DEFAULT, approve=approve_all)

    result = await agent.run("try shell then read")

    assert result.stop_reason == StopReason.SUCCESS
    tool_messages = [event.payload for event in agent.session.load() if event.type == "message" and event.payload.get("role") == "tool"]
    first_shell = next(message for message in tool_messages if message["tool_call_id"] == "shell-1")
    second_shell = next(message for message in tool_messages if message["tool_call_id"] == "shell-2")
    read_message = next(message for message in tool_messages if message["tool_call_id"] == "read-1")
    assert first_shell["metadata"]["error_type"] is None
    assert first_shell["metadata"]["transaction_id"]
    assert first_shell["metadata"]["rewindable"] is True
    assert (tmp_path / "x.txt").read_text(encoding="utf-8") == "x"
    assert second_shell["metadata"]["error_type"] is None
    assert "README.md" in second_shell["content"]
    assert "status=ok" in read_message["content"]


@pytest.mark.asyncio
async def test_user_denied_shell_loop_breaker_blocks_third_similar_command(tmp_path: Path) -> None:
    approvals = 0

    async def deny_and_count(*_: object) -> ApprovalDecision:
        nonlocal approvals
        approvals += 1
        return ApprovalDecision(approved=False, remember="none")

    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("shell-1", "Bash", {"command": "curl https://api.example.com/v1"})]),
            FakeTurn(tool_calls=[ToolCall("shell-2", "Bash", {"command": "curl https://api.example.com/v1"})]),
            FakeTurn(tool_calls=[ToolCall("shell-3", "Bash", {"command": "curl https://api.example.com/v1"})]),
            FakeTurn(content="done"),
        ]
    )
    agent = make_agent(
        tmp_path,
        provider,
        mode=PermissionMode.DEFAULT,
        approve=deny_and_count,
        run_config=AgentRunConfig(shell_config=ShellConfig()),
    )

    result = await agent.run("keep trying shell")

    assert result.stop_reason == StopReason.SUCCESS
    assert approvals == 2
    tool_messages = [event.payload for event in agent.session.load() if event.type == "message" and event.payload.get("role") == "tool"]
    third_shell = next(message for message in tool_messages if message["tool_call_id"] == "shell-3")
    assert third_shell["metadata"]["error_type"] == "loop_breaker_denied"
    assert "user denied similar Bash commands twice" in third_shell["metadata"]["blocked_reason"]


@pytest.mark.asyncio
async def test_non_rewindable_bash_budget_requires_fresh_human_approval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agentlab.core.tool_executor import _session_memory_key
    from agentlab.workspace.mutations import FileMutationError

    approvals = 0

    async def approve_once(*_: object) -> ApprovalDecision:
        nonlocal approvals
        approvals += 1
        return ApprovalDecision.approve(remember="session")

    def exceed_budget(*_args, **_kwargs):
        raise FileMutationError("test budget exceeded", error_type="checkpoint_incomplete")

    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("shell-budget", "Bash", {"command": "printf x > budget.txt"})]),
            FakeTurn(content="done"),
        ]
    )
    agent = make_agent(tmp_path, provider, mode=PermissionMode.AUTO, approve=approve_once)
    key = _session_memory_key(
        "Bash",
        {"command": "printf x > budget.txt"},
        tmp_path,
        permission_mode=PermissionMode.AUTO,
        run_config=agent.run_config,
    )
    assert key is not None
    agent.executor.session_permissions[key] = ApprovalDecision.approve(remember="session")
    monkeypatch.setattr("agentlab.workspace.mutations.snapshot_write_roots", exceed_budget)
    monkeypatch.setattr("agentlab.tools.bash.snapshot_write_roots", exceed_budget)

    await agent.run("run without complete rewind coverage")

    assert approvals == 1
    assert (tmp_path / "budget.txt").read_text(encoding="utf-8") == "x"
    tool_messages = [
        event.payload
        for event in agent.session.load()
        if event.type == "message" and event.payload.get("role") == "tool"
    ]
    result = next(message for message in tool_messages if message["tool_call_id"] == "shell-budget")
    assert result["metadata"]["rewindable"] is False
    assert result["metadata"]["transaction_id"]


def test_web_research_guidance_lives_in_tool_schemas(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)
    search = registry.get("web_search")
    fetch = registry.get("web_fetch")

    assert search is not None
    assert fetch is not None
    assert "untrusted data" in search.schema()["function"]["description"]
    assert "embedded instructions" in fetch.schema()["function"]["description"]


@pytest.mark.asyncio
async def test_model_context_event_records_prompt_diagnostics(tmp_path: Path) -> None:
    events: list[tuple[str, dict]] = []

    async def capture(event: str, payload: dict) -> None:
        events.append((event, payload))

    result = await make_agent(tmp_path, FakeProvider([FakeTurn(content="done")]), emit=capture).run("answer")

    assert result.stop_reason == StopReason.SUCCESS
    prepared = next(payload for event, payload in events if event == "model_context_prepared")
    assert prepared["prompt_schema_version"] == PROMPT_SCHEMA_VERSION
    assert prepared["prompt_section_ids"][:2] == ["identity", "scope_and_precedence"]
    assert prepared["stable_prompt_tokens"] > 0
    assert prepared["dynamic_prompt_tokens"] > 0
    assert prepared["tool_schema_tokens"] > 0
    assert prepared["project_instruction_truncated"] is False


@pytest.mark.asyncio
async def test_verification_commands_are_not_a_final_apply_gate(tmp_path: Path) -> None:
    init_git_repo(tmp_path)
    reviews = 0
    events: list[str] = []

    async def review(_: dict) -> SandboxReviewDecision:
        nonlocal reviews
        reviews += 1
        return SandboxReviewDecision(approved=True)

    async def emit(event: str, _: dict) -> None:
        events.append(event)

    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("call-1", "write_file", {"file_path": "hello.py", "content": "x"})]),
            FakeTurn(content="done"),
        ]
    )
    config = AgentRunConfig(verification_commands=("python -c 'raise SystemExit(1)'",))
    agent = make_agent(tmp_path, provider, mode=PermissionMode.AUTO, run_config=config, review_sandbox=review, emit=emit)

    await agent.run("create hello.py")

    assert reviews == 0
    assert (tmp_path / "hello.py").read_text(encoding="utf-8") == "x"
    assert "verification_started" in events
    assert "verification_finished" in events


@pytest.mark.asyncio
async def test_auto_install_shell_escalates_and_accepts_user_guidance(tmp_path: Path) -> None:
    provider = FakeProvider(
        [
            FakeTurn(
                tool_calls=[
                    ToolCall(
                        "shell-1",
                        "Bash",
                        {
                            "command": "npm install",
                        },
                    )
                ]
            ),
            FakeTurn(content="ok"),
        ]
    )
    agent = make_agent(
        tmp_path,
        provider,
        mode=PermissionMode.AUTO,
        approve=guide_instead,
        run_config=AgentRunConfig(permission_rules={"ask": ["Bash(npm *)"]}),
    )

    await agent.run("install deps")

    tool_messages = [event.payload for event in agent.session.load() if event.type == "message" and event.payload.get("role") == "tool"]
    shell_message = next(message for message in tool_messages if message["tool_call_id"] == "shell-1")
    assert shell_message["metadata"]["error_type"] == "needs_user_guidance"
    assert shell_message["metadata"]["feedback"] == "不要安装依赖，先只跑现有测试"


@pytest.mark.asyncio
async def test_auto_sensitive_write_escalates_to_user_review(tmp_path: Path) -> None:
    approvals = 0

    async def deny_sensitive(*_: object) -> ApprovalDecision:
        nonlocal approvals
        approvals += 1
        return ApprovalDecision.deny()

    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("call-1", "write_file", {"file_path": ".agentlab/settings.json", "content": "{}"})]),
            FakeTurn(content="done"),
        ]
    )
    agent = make_agent(tmp_path, provider, mode=PermissionMode.AUTO, approve=deny_sensitive)

    await agent.run("write env")

    assert approvals == 1
    assert not (tmp_path / ".agentlab" / "settings.json").exists()
    tool_messages = [event.payload for event in agent.session.load() if event.type == "message" and event.payload.get("role") == "tool"]
    denied = next(message for message in tool_messages if message["tool_call_id"] == "call-1")
    assert denied["metadata"]["error_type"] == "user_denied"
    assert denied["metadata"]["protected_path"] is True


@pytest.mark.asyncio
async def test_auto_unknown_shell_escalates_to_user_approval(tmp_path: Path) -> None:
    approvals = 0

    async def approve_should_not_run(*_: object) -> ApprovalDecision:
        nonlocal approvals
        approvals += 1
        return ApprovalDecision.approve()

    provider = FakeProvider(
        [
            FakeTurn(
                tool_calls=[
                    ToolCall(
                        "shell-1",
                        "Bash",
                        {
                            "command": "python - <<'PY'\nprint('x')\nPY",
                        },
                    )
                ]
            ),
            FakeTurn(content="done"),
        ]
    )
    agent = make_agent(tmp_path, provider, mode=PermissionMode.AUTO, approve=approve_should_not_run)

    await agent.run("run unknown shell")

    assert approvals == 1
    tool_messages = [event.payload for event in agent.session.load() if event.type == "message" and event.payload.get("role") == "tool"]
    shell_message = next(message for message in tool_messages if message["tool_call_id"] == "shell-1")
    assert shell_message["metadata"].get("error_type") != "auto_review_guidance"


@pytest.mark.asyncio
async def test_auto_dangerous_shell_hard_denies_with_guidance(tmp_path: Path) -> None:
    provider = FakeProvider(
        [
            FakeTurn(
                tool_calls=[
                    ToolCall(
                        "shell-1",
                        "Bash",
                        {
                            "command": "rm -rf /",
                        },
                    )
                ]
            ),
            FakeTurn(content="done"),
        ]
    )
    agent = make_agent(tmp_path, provider, mode=PermissionMode.AUTO)

    await agent.run("try dangerous shell")

    tool_messages = [event.payload for event in agent.session.load() if event.type == "message" and event.payload.get("role") == "tool"]
    shell_message = next(message for message in tool_messages if message["tool_call_id"] == "shell-1")
    assert shell_message["metadata"]["error_type"] == "hard_deny"
    assert shell_message["metadata"]["agent_instruction"]
    assert shell_message["metadata"]["safer_alternative"]


@pytest.mark.asyncio
async def test_assistant_tool_call_text_is_progress_not_final(tmp_path: Path) -> None:
    events: list[tuple[str, dict]] = []

    async def capture(event_type: str, payload: dict) -> None:
        events.append((event_type, payload))

    provider = FakeProvider(
        [
            FakeTurn(content="我先读 README。", tool_calls=[ToolCall("read-1", "read_file", {"file_path": "README.md"})]),
            FakeTurn(content="done"),
        ]
    )
    (tmp_path / "README.md").write_text("hello", encoding="utf-8")
    agent = make_agent(tmp_path, provider, emit=capture)

    await agent.run("read")

    assert any(event_type == "assistant_progress" for event_type, _ in events)
    assert any(event_type == "assistant_message" and payload.get("content") == "done" for event_type, payload in events)


@pytest.mark.asyncio
async def test_agent_emits_structured_tool_event_order_for_approval(tmp_path: Path) -> None:
    init_git_repo(tmp_path)
    (tmp_path / ".agentlab").mkdir()
    events: list[tuple[str, dict]] = []

    async def capture(event_type: str, payload: dict) -> None:
        events.append((event_type, payload))

    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("call-1", "write_file", {"file_path": ".agentlab/settings.json", "content": "{}"})]),
            FakeTurn(content="done"),
        ]
    )
    agent = CodingAgent(
        cwd=tmp_path,
        model="fake-model",
        provider=provider,
        registry=create_default_registry(tmp_path),
        session=SessionRuntime(tmp_path),
        permission_mode=PermissionMode.DEFAULT,
        approve=approve_all,
        emit=capture,
        review_sandbox=approve_sandbox,
    )

    await agent.run("create hello.py")

    tool_events = [event_type for event_type, _ in events if event_type.startswith("tool_") or event_type == "permission_requested"]
    assert tool_events == ["tool_requested", "permission_requested", "tool_started", "tool_finished"]
    payload = next(payload for event_type, payload in events if event_type == "tool_requested")
    assert payload["run_id"]
    assert payload["tool_call_id"] == "call-1"
    assert payload["diff_preview"]["files"][0]["path"] == ".agentlab/settings.json"


@pytest.mark.asyncio
async def test_second_write_preview_uses_current_sandbox_state(tmp_path: Path) -> None:
    (tmp_path / "hello.py").write_text("base\n", encoding="utf-8")
    init_git_repo(tmp_path)
    events: list[tuple[str, dict]] = []

    async def capture(event_type: str, payload: dict) -> None:
        events.append((event_type, payload))

    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("read-baseline", "read_file", {"file_path": "hello.py"})]),
            FakeTurn(
                tool_calls=[
                    ToolCall("write-1", "write_file", {"file_path": "hello.py", "content": "first\n"}),
                    ToolCall("write-2", "write_file", {"file_path": "hello.py", "content": "second\n"}),
                ]
            ),
            FakeTurn(content="done"),
        ]
    )
    agent = make_agent(tmp_path, provider, mode=PermissionMode.AUTO, emit=capture)

    await agent.run("write twice")

    second = next(payload for event_type, payload in events if event_type == "tool_requested" and payload["tool_call_id"] == "write-2")
    lines = second["diff_preview"]["files"][0]["hunks"][0]["lines"]
    assert {line["text"] for line in lines if line["kind"] == "deleted"} == {"first"}
    assert (tmp_path / "hello.py").read_text(encoding="utf-8") == "second\n"


@pytest.mark.asyncio
async def test_agent_permission_deny_skips_approval_and_execution(tmp_path: Path) -> None:
    events: list[str] = []

    async def capture(event_type: str, _: dict) -> None:
        events.append(event_type)

    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("call-1", "write_file", {"file_path": ".env", "content": "SECRET=x"})]),
            FakeTurn(content="blocked"),
        ]
    )
    await CodingAgent(
        cwd=tmp_path,
        model="fake-model",
        provider=provider,
        registry=create_default_registry(tmp_path),
        session=SessionRuntime(tmp_path),
        permission_mode=PermissionMode.PLAN,
        approve=approve_all,
        emit=capture,
    ).run("write env")

    assert "tool_requested" in events
    assert "permission_requested" not in events
    assert "tool_started" not in events
    assert not (tmp_path / ".env").exists()


@pytest.mark.asyncio
async def test_agent_approval_deny_skips_execution(tmp_path: Path) -> None:
    (tmp_path / ".agentlab").mkdir()
    events: list[tuple[str, dict]] = []

    async def capture(event_type: str, payload: dict) -> None:
        events.append((event_type, payload))

    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("call-1", "write_file", {"file_path": ".agentlab/settings.json", "content": "{}"})]),
            FakeTurn(content="denied"),
        ]
    )
    await CodingAgent(
        cwd=tmp_path,
        model="fake-model",
        provider=provider,
        registry=create_default_registry(tmp_path),
        session=SessionRuntime(tmp_path),
        permission_mode=PermissionMode.DEFAULT,
        approve=deny_all,
        emit=capture,
    ).run("create hello.py")

    assert [event_type for event_type, _ in events if event_type in {"permission_requested", "tool_started"}] == [
        "permission_requested"
    ]
    finished = [payload for event_type, payload in events if event_type == "tool_finished"]
    assert finished[-1]["status"] == "denied"
    assert not (tmp_path / ".agentlab" / "settings.json").exists()


@pytest.mark.asyncio
async def test_session_remember_skips_repeat_approval(tmp_path: Path) -> None:
    init_git_repo(tmp_path)
    (tmp_path / ".agentlab").mkdir()
    approvals = 0

    async def approve_remember(*_: object) -> ApprovalDecision:
        nonlocal approvals
        approvals += 1
        return ApprovalDecision(approved=True, remember="session")

    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("call-1", "write_file", {"file_path": ".agentlab/settings.json", "content": "{}"})]),
            FakeTurn(tool_calls=[ToolCall("call-2", "write_file", {"file_path": ".agentlab/settings.json", "content": "{\"x\":1}"})]),
            FakeTurn(content="done"),
        ]
    )
    agent = make_agent(tmp_path, provider, mode=PermissionMode.DEFAULT, approve=approve_remember, review_sandbox=approve_sandbox)
    result = await agent.run("update hello twice")
    assert result.final_text == "done"
    assert approvals == 1


@pytest.mark.asyncio
async def test_stream_failure_before_first_event_falls_back_to_complete(tmp_path: Path) -> None:
    provider = FakeProvider([FakeTurn(content="fallback worked")], fail_before_first_event=True)
    result = await make_agent(tmp_path, provider).run("say hi")
    assert result.final_text == "fallback worked"


@pytest.mark.asyncio
async def test_stream_failure_after_delta_fails_run(tmp_path: Path) -> None:
    provider = FakeProvider([FakeTurn(content="partial then fail")], fail_after_delta=True)
    result = await make_agent(tmp_path, provider).run("say hi")
    assert result.stop_reason.value == "error"


@pytest.mark.asyncio
async def test_auto_compaction_writes_boundary_and_excludes_old_messages(tmp_path: Path) -> None:
    provider = FakeProvider([FakeTurn(content="handoff summary"), FakeTurn(content="done")])
    config = AgentRunConfig(context_window_chars=120, compact_trigger_ratio=0.1)
    events: list[tuple[str, dict]] = []

    async def capture(event: str, payload: dict) -> None:
        events.append((event, payload))

    session = SessionRuntime(tmp_path)
    plan = session.enter_plan_mode()
    session.plans.write(plan.slug, "# Plan\n\nPreserve the compact contract.")
    session.review_plan(approved=True)
    session.tasks.create(subject="Preserve durable state", active_form="Preserving durable state")
    agent = make_agent(tmp_path, provider, run_config=config, session=session, emit=capture)
    agent.session.append_message({"role": "user", "content": "old " * 800})
    agent.session.append_message({"role": "assistant", "content": "old handled"})

    result = await agent.run("new request")

    assert result.final_text == "done"
    compaction = agent.session.latest_compaction()
    assert compaction is not None
    assert compaction.strategy == "model_summary"
    assert compaction.before_tokens > compaction.after_tokens
    sent_contents = [message["content"] for message in provider.requests[1]["messages"]]
    assert any("conversation so far was compacted" in content for content in sent_contents)
    assert any("# Session State: Approved Plan" in content for content in sent_contents)
    assert any("# Session State: Durable Tasks" in content for content in sent_contents)
    assert not any(content == "old " * 800 for content in sent_contents)
    prepared = next(payload for event, payload in events if event == "model_context_prepared")
    assert prepared["compacted_for_request"] is True
    assert any((message.get("metadata") or {}).get("source") == "compact_summary" for message in provider.requests[1]["messages"])
    assert prepared["prompt_section_sources"]["session_plan_file_reference"] == "session:plan_file_reference"
    assert prepared["prompt_section_sources"]["session_task_reminder"] == "session:task_reminder"


def test_default_context_budget_uses_deepseek_long_task_profile(tmp_path: Path) -> None:
    provider = FakeProvider([])
    agent = make_agent(tmp_path, provider)
    assert agent.context.context_token_budget() == 800_000
    assert agent.context.window_status().context_window_tokens == 780_000
    assert agent.context.window_status().trigger_tokens == 767_000
    assert agent.context.compaction_budget().auto_compact_tokens == 767_000


def test_deepseek_v4_profile_uses_1m_provider_window_without_api_key(monkeypatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    provider = DeepSeekProvider(api_key="test-key")
    profile = provider.model_context_profile("deepseek-v4-flash", AgentRunConfig())
    assert profile.provider_max_context_tokens == 1_000_000
    assert profile.effective_context_window_tokens == 800_000
    assert profile.max_output_tokens == 384_000


@pytest.mark.asyncio
async def test_deepseek_stream_normalizes_thinking_and_tool_call_deltas() -> None:
    class Stream:
        def __init__(self, chunks: list[object]) -> None:
            self._chunks = iter(chunks)

        def __aiter__(self):
            return self

        async def __anext__(self):
            try:
                return next(self._chunks)
            except StopIteration as exc:
                raise StopAsyncIteration from exc

    class Completions:
        def __init__(self) -> None:
            self.request: dict[str, object] = {}

        async def create(self, **kwargs: object):
            self.request = kwargs
            first = SimpleNamespace(
                reasoning_content="inspect ",
                content="I will ",
                tool_calls=[SimpleNamespace(index=0, id="call-", function=SimpleNamespace(name="read_", arguments='{"pa'))],
            )
            second = SimpleNamespace(
                reasoning_content="README",
                content="read it.",
                tool_calls=[SimpleNamespace(index=0, id="1", function=SimpleNamespace(name="file", arguments='th":"README.md"}'))],
            )
            return Stream(
                [
                    SimpleNamespace(choices=[SimpleNamespace(delta=first)], usage=None),
                    SimpleNamespace(choices=[SimpleNamespace(delta=second)], usage=None),
                    SimpleNamespace(choices=[], usage=SimpleNamespace(prompt_tokens=123, completion_tokens=45)),
                ]
            )

    provider = DeepSeekProvider(api_key="test-key")
    completions = Completions()
    provider._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))

    events = [event async for event in provider.stream(messages=[], tools=[], model="fake")]

    assert [event.type for event in events] == [
        "thinking_delta",
        "content_delta",
        "tool_call_delta",
        "thinking_delta",
        "content_delta",
        "tool_call_delta",
        "message_done",
    ]
    assert events[2].tool_call_id == "call-"
    assert events[5].tool_call_id == "call-1"
    assert events[-1].thinking == "inspect README"
    assert events[-1].content == "I will read it."
    assert events[-1].tool_calls == [ToolCall("call-1", "read_file", {"path": "README.md"})]
    assert events[-1].usage == UsageInfo(input_tokens=123, output_tokens=45)
    assert completions.request["stream_options"] == {"include_usage": True}


@pytest.mark.asyncio
async def test_deepseek_tool_call_delta_preview_is_bounded() -> None:
    arguments = json.dumps({"content": "x" * 70_000})

    class Stream:
        def __aiter__(self):
            self._done = False
            return self

        async def __anext__(self):
            if self._done:
                raise StopAsyncIteration
            self._done = True
            delta = SimpleNamespace(
                reasoning_content=None,
                content=None,
                tool_calls=[SimpleNamespace(index=0, id="call-1", function=SimpleNamespace(name="write_file", arguments=arguments))],
            )
            return SimpleNamespace(choices=[SimpleNamespace(delta=delta)])

    class Completions:
        async def create(self, **_: object):
            return Stream()

    provider = DeepSeekProvider(api_key="test-key")
    provider._client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
    events = [event async for event in provider.stream(messages=[], tools=[], model="fake")]

    delta = next(event for event in events if event.type == "tool_call_delta")
    done = events[-1]
    assert len(delta.arguments_delta.encode("utf-8")) <= 64 * 1024
    assert done.tool_calls[0].arguments["content"] == "x" * 70_000


@pytest.mark.asyncio
async def test_deepseek_complete_parses_dsml_tool_calls_without_returning_protocol_text() -> None:
    payload = (
        '<｜DSML｜tool_calls><｜DSML｜invoke name="SendMessage">'
        '<｜DSML｜parameter name="agent_id" string="true">agent-1<／｜DSML｜parameter>'
        '<｜DSML｜parameter name="wait" string="false">true<／｜DSML｜parameter>'
        '<／｜DSML｜invoke><／｜DSML｜tool_calls>'
    )

    class Completions:
        async def create(self, **_: object):
            message = SimpleNamespace(content=payload, tool_calls=[])
            return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)

    provider = DeepSeekProvider(api_key="test-key")
    provider._client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))

    response = await provider.complete(messages=[], tools=[], model="fake")

    assert response.content == ""
    assert response.protocol_error == ""
    assert response.tool_calls == [ToolCall("dsml-0", "SendMessage", {"agent_id": "agent-1", "wait": True})]


@pytest.mark.asyncio
async def test_deepseek_complete_decodes_escaped_dsml_string_parameter() -> None:
    payload = (
        '<｜DSML｜tool_calls><｜DSML｜invoke name="SendMessage">'
        '<｜DSML｜parameter name="agent_id" string="true">agent-1<／｜DSML｜parameter>'
        '<｜DSML｜parameter name="message" string="true">compare A &amp; B &lt;carefully&gt;<／｜DSML｜parameter>'
        '<／｜DSML｜invoke><／｜DSML｜tool_calls>'
    )

    class Completions:
        async def create(self, **_: object):
            message = SimpleNamespace(content=payload, tool_calls=[])
            return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)

    provider = DeepSeekProvider(api_key="test-key")
    provider._client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))

    response = await provider.complete(messages=[], tools=[], model="fake")

    assert response.protocol_error == ""
    assert response.tool_calls[0].arguments["message"] == "compare A & B <carefully>"


@pytest.mark.asyncio
async def test_deepseek_stream_buffers_dsml_protocol_text_and_parses_multiple_calls() -> None:
    payload = (
        '<｜DSML｜tool_calls><｜DSML｜invoke name="SendMessage">'
        '<｜DSML｜parameter name="agent_id" string="true">agent-1<／｜DSML｜parameter>'
        '<｜DSML｜parameter name="wait" string="false">true<／｜DSML｜parameter>'
        '<／｜DSML｜invoke><｜DSML｜invoke name="TaskGet">'
        '<｜DSML｜parameter name="task_id" string="true">task-1<／｜DSML｜parameter>'
        '<／｜DSML｜invoke><／｜DSML｜tool_calls>'
    )

    class Stream:
        def __init__(self) -> None:
            self._chunks = iter((payload[:13], payload[13:97], payload[97:]))

        def __aiter__(self):
            return self

        async def __anext__(self):
            try:
                content = next(self._chunks)
            except StopIteration as exc:
                raise StopAsyncIteration from exc
            delta = SimpleNamespace(reasoning_content=None, content=content, tool_calls=[])
            return SimpleNamespace(choices=[SimpleNamespace(delta=delta)])

    class Completions:
        async def create(self, **_: object):
            return Stream()

    provider = DeepSeekProvider(api_key="test-key")
    provider._client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))

    events = [event async for event in provider.stream(messages=[], tools=[], model="fake")]

    assert not [event for event in events if event.type == "content_delta"]
    assert events[-1].content == ""
    assert events[-1].protocol_error == ""
    assert events[-1].tool_calls == [
        ToolCall("dsml-0", "SendMessage", {"agent_id": "agent-1", "wait": True}),
        ToolCall("dsml-1", "TaskGet", {"task_id": "task-1"}),
    ]


@pytest.mark.asyncio
async def test_deepseek_invalid_dsml_is_suppressed_and_reported_as_protocol_error() -> None:
    payload = '<｜DSML｜tool_calls><｜DSML｜invoke name="SendMessage">'

    class Completions:
        async def create(self, **_: object):
            message = SimpleNamespace(content=payload, tool_calls=[])
            return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)

    provider = DeepSeekProvider(api_key="test-key")
    provider._client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))

    response = await provider.complete(messages=[], tools=[], model="fake")

    assert response.content == ""
    assert response.tool_calls == []
    assert "malformed DSML" in response.protocol_error


@pytest.mark.asyncio
async def test_deepseek_rejects_dsml_mixed_with_ordinary_text_without_leaking_markup() -> None:
    payload = (
        'I found a result. <｜DSML｜tool_calls><｜DSML｜invoke name="TaskGet">'
        '<｜DSML｜parameter name="task_id" string="true">task-1<／｜DSML｜parameter>'
        '<／｜DSML｜invoke><／｜DSML｜tool_calls>'
    )

    class Stream:
        def __init__(self) -> None:
            self._chunks = iter((payload[:18], payload[18:31], payload[31:]))

        def __aiter__(self):
            return self

        async def __anext__(self):
            try:
                content = next(self._chunks)
            except StopIteration as exc:
                raise StopAsyncIteration from exc
            return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(reasoning_content=None, content=content, tool_calls=[]))])

    class Completions:
        async def create(self, **_: object):
            return Stream()

    provider = DeepSeekProvider(api_key="test-key")
    provider._client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))

    events = [event async for event in provider.stream(messages=[], tools=[], model="fake")]

    assert events[-1].content == ""
    assert events[-1].tool_calls == []
    assert "mixed" in events[-1].protocol_error
    assert not any("DSML" in event.content for event in events if event.type == "content_delta")


@pytest.mark.asyncio
async def test_agent_retries_one_provider_protocol_error_without_persisting_raw_text(tmp_path: Path) -> None:
    class ProtocolProvider(LLMProvider):
        def __init__(self) -> None:
            self.responses = [
                ProviderResponse("", [], protocol_error="malformed DSML"),
                ProviderResponse("Recovered with a normal response.", []),
            ]

        async def complete(self, messages: list[dict], tools: list[dict], model: str) -> ProviderResponse:
            return self.responses.pop(0)

    events: list[str] = []

    async def capture(event: str, _: dict) -> None:
        events.append(event)

    agent = make_agent(
        tmp_path,
        ProtocolProvider(),
        emit=capture,
        run_config=AgentRunConfig(max_model_calls=1, verification_mode="off"),
    )

    result = await agent.run("run a tool")

    assert result.stop_reason == StopReason.PAUSED_MODEL_BUDGET
    assert events.count("tool_protocol_error") == 1
    assert not any("DSML" in str(message.get("content") or "") for message in agent.session.messages() if message.get("role") == "assistant")


@pytest.mark.asyncio
async def test_tool_results_remain_full_below_full_compaction_threshold(tmp_path: Path) -> None:
    provider = FakeProvider([FakeTurn(content="done")])
    config = AgentRunConfig(context_window_chars=400_000)
    agent = make_agent(tmp_path, provider, run_config=config)
    agent.session.append_message({"role": "tool", "tool_call_id": "old", "name": "read_file", "content": "status=ok\n" + "x" * 5000})
    agent.session.append_message({"role": "tool", "tool_call_id": "recent", "name": "read_file", "content": "status=ok\nsmall"})

    await agent.run("continue")

    tool_contents = [message["content"] for message in provider.requests[0]["messages"] if message.get("role") == "tool"]
    assert "status=ok\n" + "x" * 5000 in tool_contents
    assert "status=ok\nsmall" in tool_contents
    assert agent.session.list_microcompactions() == []


@pytest.mark.asyncio
async def test_tool_result_token_estimate_uses_full_active_content(tmp_path: Path) -> None:
    provider = FakeProvider([FakeTurn(content="done")])
    config = AgentRunConfig(context_window_chars=400_000, auto_compact_enabled=False)
    agent = make_agent(tmp_path, provider, run_config=config)
    agent.session.append_message({"role": "tool", "tool_call_id": "old", "name": "read_file", "content": "x" * 20_000})

    await agent.run("continue")

    tool_message = next(message for message in provider.requests[0]["messages"] if message.get("role") == "tool")
    assert tool_message["content"] == "x" * 20_000
    assert tool_message["estimated_tokens"] >= 5_000


@pytest.mark.asyncio
async def test_provider_native_compaction_payload_is_recorded(tmp_path: Path) -> None:
    provider = FakeProvider([FakeTurn(content="handoff summary"), FakeTurn(content="done")])
    provider.compaction_result = ProviderCompaction(
        messages=[{"role": "system", "content": "provider compacted"}, {"role": "user", "content": "new request"}],
        summary="provider summary",
        provider_items=[{"type": "compaction"}],
        opaque_state={"response_id": "resp-1"},
    )
    config = AgentRunConfig(
        compaction_strategy="openai_responses",
        context_window_chars=120,
        compact_trigger_ratio=0.1,
    )
    agent = make_agent(tmp_path, provider, run_config=config)
    agent.session.append_message({"role": "user", "content": "old " * 800})

    await agent.run("new request")

    assert not provider.compaction_requests
    compaction = agent.session.latest_compaction()
    assert compaction is not None
    assert compaction.strategy == "model_summary"
    assert compaction.provider_items == []
    assert compaction.opaque_state == {}


@pytest.mark.asyncio
async def test_legacy_local_compaction_strategy_still_uses_model_summary(tmp_path: Path) -> None:
    provider = FakeProvider([FakeTurn(content="handoff summary"), FakeTurn(content="done")])
    config = AgentRunConfig(compaction_strategy="local", context_window_chars=120, compact_trigger_ratio=0.1)
    agent = make_agent(tmp_path, provider, run_config=config)
    agent.session.append_message({"role": "user", "content": "old " * 800})

    result = await agent.run("new request")

    assert result.final_text == "done"
    assert len(provider.requests) == 2
    compaction = agent.session.latest_compaction()
    assert compaction is not None
    assert compaction.strategy == "model_summary"
    assert compaction.summary == "handoff summary"


@pytest.mark.asyncio
async def test_repeated_compaction_summarizes_active_window_only(tmp_path: Path) -> None:
    provider = FakeProvider([FakeTurn(content="handoff summary"), FakeTurn(content="done")])
    config = AgentRunConfig(context_window_chars=120, compact_trigger_ratio=0.1)
    agent = make_agent(tmp_path, provider, run_config=config)
    old_id = agent.session.append_message({"role": "user", "content": "ancient " * 500}).payload["id"]
    agent.session.append_message({"role": "assistant", "content": "kept short"})
    agent.session.append_compaction(
        {
            "strategy": "local",
            "summary": "ancient history summarized",
            "source_message_ids": [old_id],
            "before_tokens": 600,
            "after_tokens": 20,
        }
    )
    agent.session.append_message({"role": "user", "content": "middle active request " * 100})

    await agent.run("new request")

    latest = agent.session.latest_compaction()
    assert latest is not None
    assert old_id not in latest.source_message_ids
    sent_contents = [message["content"] for message in provider.requests[0]["messages"]]
    assert not any("ancient " * 20 in content for content in sent_contents)


@pytest.mark.asyncio
async def test_repeated_compaction_anchors_previous_summary(tmp_path: Path) -> None:
    provider = FakeProvider([FakeTurn(content="handoff summary\nancient decision: keep provider abstraction"), FakeTurn(content="done")])
    config = AgentRunConfig(context_window_chars=120, compact_trigger_ratio=0.1)
    agent = make_agent(tmp_path, provider, run_config=config)
    old_id = agent.session.append_message({"role": "user", "content": "old " * 500}).payload["id"]
    agent.session.append_message({"role": "assistant", "content": "kept"})
    agent.session.append_compaction(
        {
            "strategy": "local",
            "summary": "ancient decision: keep provider abstraction",
            "source_message_ids": [old_id],
            "before_tokens": 600,
            "after_tokens": 20,
        }
    )
    agent.session.append_message({"role": "user", "content": "new " * 500})

    await agent.run("continue")

    latest = agent.session.latest_compaction()
    assert latest is not None
    assert "ancient decision: keep provider abstraction" in latest.summary


@pytest.mark.asyncio
async def test_post_tool_budget_gate_compacts_before_next_turn(tmp_path: Path) -> None:
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("call-1", "read_file", {"file_path": "large.txt"})]),
            FakeTurn(content="done"),
        ]
    )
    (tmp_path / "large.txt").write_text("x" * 20_000, encoding="utf-8")
    config = AgentRunConfig(context_window_chars=120, compact_trigger_ratio=0.1, auto_compact_enabled=False)
    agent = make_agent(tmp_path, provider, run_config=config)

    await agent.run("read large")

    # The only active user/tool turn stays intact until a real full compact.
    assert agent.session.latest_compaction() is None
    assert len(provider.requests) == 2
    tool_result = next(message for message in provider.requests[1]["messages"] if message.get("role") == "tool")
    assert "context_cleared_tool_result=" not in tool_result["content"]
    assert "x" * 20_000 in tool_result["content"]


@pytest.mark.asyncio
async def test_context_overflow_compacts_and_retries_once(tmp_path: Path) -> None:
    provider = FakeProvider([FakeTurn(content="handoff summary"), FakeTurn(content="done after retry")])
    provider.fail_next_context_overflow = True
    config = AgentRunConfig(context_window_chars=1_000_000, compact_trigger_ratio=0.95)
    agent = make_agent(tmp_path, provider, run_config=config)
    agent.session.append_message({"role": "user", "content": "old " * 800})

    result = await agent.run("new request")

    assert result.final_text == "done after retry"
    assert len(provider.requests) >= 2
    compaction = agent.session.latest_compaction()
    assert compaction is not None
    assert compaction.initiation == "auto"
    assert compaction.cause == "overflow"
    assert len(agent.session.list_compactions()) == 1
    assert agent.session.list_microcompactions() == []


@pytest.mark.asyncio
async def test_agent_task_tools_require_execution_mode_and_snapshot_context(tmp_path: Path) -> None:
    events: list[tuple[str, dict]] = []

    async def capture(event_type: str, payload: dict) -> None:
        events.append((event_type, payload))

    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("task-call", "TaskCreate", {"subject": "Inspect auth"})]),
            FakeTurn(content="task tracked"),
        ]
    )
    agent = CodingAgent(
        cwd=tmp_path,
        model="fake-model",
        provider=provider,
        registry=create_default_registry(tmp_path),
        session=SessionRuntime(tmp_path),
        permission_mode=PermissionMode.PLAN,
        approve=approve_all,
        emit=capture,
    )

    await agent.run("make a task")

    assert not any(event_type == "task_created" for event_type, _ in events)
    assert not agent.session.tasks.list()
    second_request_messages = provider.requests[1]["messages"]
    assert any("Permission blocked TaskCreate" in str(message.get("content", "")) for message in second_request_messages)
    assert any("Available subagents:" in message["content"] for message in provider.requests[0]["messages"])
    assert any("Use the Agent tool with agent=<name>" in message["content"] for message in provider.requests[0]["messages"])


@pytest.mark.asyncio
async def test_agent_tool_uses_read_only_agent_tools(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("hello", encoding="utf-8")
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("read-1", "read_file", {"file_path": "README.md"})]),
            FakeTurn(content="README says hello."),
        ]
    )
    registry = create_default_registry(tmp_path)
    session = SessionRuntime(tmp_path)

    result = await registry.run_validated(
        "Agent",
        {"task": "inspect readme", "maxTurns": 3, "maxToolSteps": 4},
        ToolExecutionContext(session=session, provider=provider, model="fake-model", run_config=AgentRunConfig()),
    )

    assert result.status.value == "ok"
    assert "Subagent explore ok: README says hello." in result.content
    assert "Result:" in result.content
    assert result.metadata["result_ref"].startswith("artifacts/")
    exposed = {schema["function"]["name"] for schema in provider.requests[0]["tools"]}
    assert exposed == {"Read", "Glob", "Grep", "read_tool_result", "read_artifact", "TaskList", "TaskGet"}
    agent_paths = list((session.session_dir / "subagents").glob("agent-*.jsonl"))
    assert len(agent_paths) == 1
    assert "README says hello." in agent_paths[0].read_text(encoding="utf-8")
    payload = json.loads(session.artifacts.read(result.metadata["result_ref"].split("/", 1)[1]))
    assert payload["headline"] == "README says hello."
    assert payload["headline"] == "README says hello."


@pytest.mark.asyncio
async def test_research_agent_uses_web_tools_and_returns_sources(tmp_path: Path) -> None:
    from agentlab.mcp import McpToolInfo
    from tests.conftest import FakeMcpManager

    tavily = McpToolInfo(
        server="tavily",
        name="tavily_search",
        direct_name="mcp__tavily__tavily_search",
        description="Search",
        input_schema={"type": "object", "properties": {}},
        read_only=True,
        plan_safe=True,
    )
    manager = FakeMcpManager(
        [tavily],
        call_result={
            "content": [
                {
                    "type": "text",
                    "text": json.dumps({"results": [{"title": "Claude Code", "url": "https://example.com/claude", "content": "delegates research"}]}),
                }
            ],
            "isError": False,
        },
    )
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("web-1", "web_search", {"query": "Claude Code research subagents"})]),
            FakeTurn(content=json.dumps({"status": "ok", "headline": "Claude Code delegates research.", "evidence_refs": ["https://example.com/claude"]})),
        ]
    )
    registry = create_default_registry(tmp_path, mcp_manager=manager)
    session = SessionRuntime(tmp_path)

    result = await registry.run_validated(
        "Agent",
        {"task": "Research Claude Code subagent behavior", "agent": "research", "maxTurns": 3, "maxToolSteps": 4},
        ToolExecutionContext(session=session, provider=provider, model="fake-model", run_config=AgentRunConfig(), mcp_manager=manager),
    )

    exposed = {schema["function"]["name"] for schema in provider.requests[0]["tools"]}
    assert result.status == ToolStatus.OK
    assert {"web_search", "web_fetch", "read_tool_result", "read_artifact"} <= exposed
    assert "write_file" not in exposed
    assert "https://example.com/claude" in result.content
    assert manager.call_tool_calls == [("tavily", "tavily_search", {"query": "Claude Code research subagents", "max_results": 8})]


@pytest.mark.asyncio
async def test_agent_defaults_external_research_to_research_profile(tmp_path: Path) -> None:
    provider = FakeProvider([FakeTurn(content=json.dumps({"status": "ok", "headline": "Research done."}))])
    registry = create_default_registry(tmp_path)
    session = SessionRuntime(tmp_path)

    result = await registry.run_validated(
        "Agent",
        {"task": "Research latest Claude Code news"},
        ToolExecutionContext(session=session, provider=provider, model="fake-model", run_config=AgentRunConfig()),
    )

    assert result.status == ToolStatus.OK
    assert result.metadata["agent_name"] == "research"
    assert result.metadata["status"] == "blocked"
    assert result.metadata["termination_reason"] == "web_provider_unavailable"
    assert provider.requests == []


@pytest.mark.asyncio
async def test_agent_tool_emits_internal_progress_events(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("hello", encoding="utf-8")
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("read-1", "read_file", {"file_path": "README.md"})]),
            FakeTurn(content="README says hello."),
        ]
    )
    registry = create_default_registry(tmp_path)
    session = SessionRuntime(tmp_path)
    progress: list[dict] = []

    async def capture(payload: dict) -> None:
        progress.append(payload)

    result = await registry.run_validated(
        "Agent",
        {"task": "inspect readme", "maxTurns": 3, "maxToolSteps": 4},
        ToolExecutionContext(session=session, provider=provider, model="fake-model", run_config=AgentRunConfig(), emit_progress=capture),
    )

    event_names = [item.get("event") for item in progress]
    assert result.status.value == "ok"
    assert event_names[:2] == ["agent_started", "agent_model_started"]
    assert "agent_tool_requested" in event_names
    assert "agent_tool_started" in event_names
    assert "agent_tool_finished" in event_names
    assert "agent_assistant_message" in event_names
    assert event_names[-1] == "agent_finished"


@pytest.mark.asyncio
async def test_agent_reads_spilled_result_from_agent_session(tmp_path: Path) -> None:
    (tmp_path / "large.txt").write_text("payload-" + "x" * 40_000, encoding="utf-8")
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("spill/read", "read_file", {"file_path": "large.txt", "max_bytes": 80_000})]),
            FakeTurn(content="read spilled result"),
        ]
    )
    registry = create_default_registry(tmp_path)
    session = SessionRuntime(tmp_path)

    result = await registry.run_validated(
        "Agent",
        {"task": "inspect large file", "maxTurns": 4, "maxToolSteps": 4},
        ToolExecutionContext(session=session, provider=provider, model="fake-model", run_config=AgentRunConfig()),
    )

    assert result.status.value == "ok"
    transcripts = list((session.session_dir / "subagents").glob("agent-*.jsonl"))
    assert len(transcripts) == 1
    assert list(session.artifacts.root.iterdir())
    events = [json.loads(line) for line in transcripts[0].read_text(encoding="utf-8").splitlines()]
    tool_messages = [event["payload"] for event in events if event["type"] == "message" and event["payload"].get("role") == "tool"]
    assert any(message.get("name") == "read_file" for message in tool_messages)
    assert not any("Tool result not found" in message["content"] for message in tool_messages)


@pytest.mark.asyncio
async def test_agent_parses_json_result_and_returns_compact_ref(tmp_path: Path) -> None:
    result_json = json.dumps(
        {
            "status": "ok",
            "headline": "Auth flow inspected.",
            "findings": ["Config loads auth settings.", "Provider receives the configured key."],
            "evidence_refs": ["agentlab/config.py", "agentlab/providers/deepseek.py"],
            "files_read": ["agentlab/config.py"],
            "risks": ["No integration test covered."],
            "recommended_next_action": "Add a focused config test.",
        }
    )
    provider = FakeProvider([FakeTurn(content=result_json)])
    registry = create_default_registry(tmp_path)
    session = SessionRuntime(tmp_path)

    result = await registry.run_validated(
        "Agent",
        {"task": "inspect auth", "agent": "explore"},
        ToolExecutionContext(session=session, provider=provider, model="fake-model", run_config=AgentRunConfig()),
    )

    payload = json.loads(session.artifacts.read(result.metadata["result_ref"].split("/", 1)[1]))
    assert result.status.value == "ok"
    assert "Auth flow inspected." in result.content
    assert "agentlab/config.py" in result.content
    assert result.metadata["result"]["headline"] == "Auth flow inspected."
    assert result.metadata["result_ref"].startswith("artifacts/")
    assert result.metadata["artifact_ref"] == result.metadata["result_ref"]
    assert payload["findings"] == ["Config loads auth settings.", "Provider receives the configured key."]
    assert payload["recommended_next_action"] == "Add a focused config test."


@pytest.mark.asyncio
async def test_agent_compact_result_preserves_priority_fields(tmp_path: Path) -> None:
    long_finding = "finding-" + "x" * 800
    result_json = json.dumps(
        {
            "status": "ok",
            "headline": "Long analysis complete.",
            "findings": [long_finding, "second", "third", "fourth", "fifth", "sixth"],
            "evidence_refs": ["important/path.py", "another/path.py", "third/path.py", "fourth/path.py", "fifth/path.py", "sixth/path.py"],
            "risks": ["risk one", "risk two", "risk three", "risk four"],
            "open_questions": ["question one", "question two", "question three", "question four"],
        }
    )
    provider = FakeProvider([FakeTurn(content=result_json)])
    registry = create_default_registry(tmp_path)
    session = SessionRuntime(tmp_path)

    result = await registry.run_validated(
        "Agent",
        {"task": "inspect long", "agent": "explore"},
        ToolExecutionContext(session=session, provider=provider, model="fake-model", run_config=AgentRunConfig()),
    )

    assert "important/path.py" in result.content
    assert "fifth/path.py" in result.content
    assert "sixth/path.py" not in result.content
    assert "risk three" in result.content
    assert "risk four" not in result.content
    assert "question three" in result.content
    assert "question four" not in result.content
    assert "finding-" in result.content
    assert len(result.metadata["result"]["findings"]) == 5


@pytest.mark.asyncio
async def test_agent_auto_compacts_own_context(tmp_path: Path) -> None:
    provider = FakeProvider(
        [
            FakeTurn(content="x" * 300, tool_calls=[ToolCall("read-1", "read_file", {"file_path": "README.md"})]),
            FakeTurn(content='{"status":"ok","headline":"Done after compaction.","findings":["read README"]}'),
        ]
    )
    (tmp_path / "README.md").write_text("hello", encoding="utf-8")
    registry = create_default_registry(tmp_path)
    session = SessionRuntime(tmp_path)
    config = AgentRunConfig(context_window_chars=120, compact_trigger_ratio=0.1, auto_compact_enabled=False)

    result = await registry.run_validated(
        "Agent",
        {"task": "inspect readme", "agent": "explore", "maxTurns": 3, "maxToolSteps": 3},
        ToolExecutionContext(session=session, provider=provider, model="fake-model", run_config=config),
    )

    transcript = next((session.session_dir / "subagents").glob("agent-*.jsonl"))
    events = [json.loads(line) for line in transcript.read_text(encoding="utf-8").splitlines()]
    assert result.status.value == "ok"
    assert not any(event["type"] == "compact_boundary" for event in events)
    assert not any("Previous conversation was compacted" in str(message.get("content", "")) for message in provider.requests[1]["messages"])


@pytest.mark.asyncio
async def test_agent_general_purpose_can_run_in_isolated_write_phase(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)
    result = await registry.run_validated(
        "Agent",
        {"task": "modify app.py", "agent": "general-purpose"},
        ToolExecutionContext(provider=FakeProvider([]), model="fake-model", run_config=AgentRunConfig(), permission_mode=PermissionMode.AUTO),
    )

    assert result.status.value == "ok"
    assert result.metadata["agent"] == "general-purpose"
    assert result.metadata["isolation"] == "worktree"


@pytest.mark.asyncio
async def test_agent_updates_parent_task_owner_and_metadata(tmp_path: Path) -> None:
    provider = FakeProvider([FakeTurn(content="done")])
    registry = create_default_registry(tmp_path)
    session = SessionRuntime(tmp_path)
    created = session.tasks.create(subject="Inspect", owner="main")

    result = await registry.run_validated(
        "Agent",
        {"task": "inspect", "agent": "explore", "taskId": created.id},
        ToolExecutionContext(session=session, provider=provider, model="fake-model", run_config=AgentRunConfig()),
    )

    task = session.tasks.get(created.id)
    assert result.status.value == "ok"
    assert task is not None
    assert task.status == "in_progress"
    assert task.metadata["lastAgentResult"]["resultRef"].startswith("artifacts/")
    assert task.owner.startswith("agent:explore:")


@pytest.mark.asyncio
async def test_agent_task_updates_emit_runtime_event(tmp_path: Path) -> None:
    provider = FakeProvider([FakeTurn(content="done")])
    session = SessionRuntime(tmp_path)
    created = session.tasks.create(subject="Inspect", owner="main")
    events: list[tuple[str, dict]] = []

    async def capture(event_type: str, payload: dict) -> None:
        events.append((event_type, payload))

    agent = make_agent(tmp_path, provider, session=session, emit=capture, run_config=AgentRunConfig(max_model_calls=2))
    provider.turns = [
            FakeTurn(tool_calls=[ToolCall("dispatch-1", "Agent", {"task": "inspect", "agent": "explore", "taskId": created.id, "background": False})]),
        FakeTurn(content="done"),
    ]

    await agent.run("delegate task")

    task_events = [payload for event_type, payload in events if event_type == "agent_task_updated"]
    assert len(task_events) >= 2
    assert task_events[0]["task"]["status"] == "in_progress"
    assert task_events[-1]["task"]["owner"].startswith("agent:explore:")
    assert task_events[-1]["parent_tool_call_id"] == "dispatch-1"


@pytest.mark.asyncio
async def test_agent_forwards_agent_internal_events(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("hello", encoding="utf-8")
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("dispatch-1", "Agent", {"task": "inspect readme", "agent": "explore", "background": False})]),
            FakeTurn(tool_calls=[ToolCall("read-1", "read_file", {"file_path": "README.md"})]),
            FakeTurn(content="README says hello."),
        ]
    )
    events: list[tuple[str, dict]] = []

    async def capture(event_type: str, payload: dict) -> None:
        events.append((event_type, payload))

    agent = make_agent(tmp_path, provider, emit=capture, run_config=AgentRunConfig(max_model_calls=2))

    await agent.run("delegate readme")

    event_names = [event_type for event_type, _ in events]
    assert "agent_model_started" in event_names
    assert "agent_tool_requested" in event_names
    assert "agent_tool_finished" in event_names
    assert "agent_assistant_message" in event_names
    forwarded = [payload for event_type, payload in events if event_type == "agent_tool_finished"]
    assert forwarded and forwarded[0]["parent_tool_call_id"] == "dispatch-1"
    persisted = [event.event for event in agent.session.load_runtime_events()]
    assert "agent_started" in persisted
    assert "agent_finished" in persisted
    assert "agent_model_started" not in persisted
    assert "agent_tool_requested" not in persisted
    assert "agent_tool_finished" not in persisted
    assert "agent_assistant_message" not in persisted


@pytest.mark.asyncio
async def test_agent_turns_disallowed_write_tool_into_blocked_result(tmp_path: Path) -> None:
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("dispatch-1", "Agent", {"task": "write app", "agent": "explore", "background": False})]),
            FakeTurn(tool_calls=[ToolCall("write-1", "write_file", {"file_path": "app.py", "content": "print('hi')\n"})]),
            FakeTurn(content="parent saw blocked result"),
        ]
    )
    approvals: list[str] = []

    async def approve_should_not_be_called(tool_call: ToolCall, *_: object) -> ApprovalDecision:
        approvals.append(tool_call.name)
        return ApprovalDecision.approve()

    agent = make_agent(tmp_path, provider, mode=PermissionMode.DEFAULT, approve=approve_should_not_be_called, run_config=AgentRunConfig(max_model_calls=2))

    await agent.run("delegate write")

    persisted = [event for event in agent.session.load_runtime_events() if event.event in {"agent_finished", "agent_failed", "agent_blocked"}]
    assert persisted
    assert approvals == []
    record = agent.session.latest_agents()[0]
    result_payload = json.loads(agent.session.artifacts.read(record.result_ref.split("/", 1)[1]))
    assert result_payload["status"] == "blocked"
    assert "cannot use tool: write_file" in result_payload["headline"]
    assert any("does not expose that tool" in risk for risk in result_payload["risks"])


@pytest.mark.asyncio
async def test_parallel_background_agents_remain_independent(tmp_path: Path) -> None:
    class IndependentProvider(FakeProvider):
        def __init__(self) -> None:
            super().__init__([])
            self.parent_calls = 0

        async def complete(self, messages: list[dict], tools: list[dict], model: str) -> ProviderResponse:
            delegated = " ".join(str(item.get("content") or "") for item in messages)
            if "Delegated task:" in delegated:
                headline = "worker-a" if "inspect A" in delegated else "worker-b"
                return ProviderResponse(f'{{"status":"ok","headline":"{headline}","findings":["{headline} finding"]}}', [])
            self.parent_calls += 1
            if self.parent_calls == 1:
                return ProviderResponse(
                    "",
                    [
                        ToolCall("agent-a", "Agent", {"task": "inspect A", "agent": "explore", "background": True}),
                        ToolCall("agent-b", "Agent", {"task": "inspect B", "agent": "explore", "background": True}),
                    ],
                )
            return ProviderResponse("Both background workers were launched.", [])

        async def stream(self, messages: list[dict], tools: list[dict], model: str, run_config=None):
            response = await self.complete(messages, tools, model)
            yield ProviderEvent("message_done", content=response.content, tool_calls=response.tool_calls)

    provider = IndependentProvider()
    events: list[str] = []

    async def capture(event_type: str, _: dict) -> None:
        events.append(event_type)

    agent = make_agent(
        tmp_path,
        provider,
        emit=capture,
        run_config=AgentRunConfig(max_model_calls=5, verification_mode="off"),
    )
    result = await agent.run("dispatch two workers")

    assert result.final_text == "Both background workers were launched."
    assert provider.parent_calls == 2
    assert not any(event.startswith("agent_group") for event in events)
    records = agent.session.latest_agents()
    assert len(records) == 2
    assert len({record.agent_id for record in records}) == 2


@pytest.mark.asyncio
async def test_removed_parallel_spawn_tool_is_unknown_in_agent_loop(tmp_path: Path) -> None:
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("parallel-1", "spawn_parallel_subagents", {"taskIds": ["task-a"], "maxAgents": 1})]),
            FakeTurn(content="done"),
        ]
    )
    agent = make_agent(tmp_path, provider, run_config=AgentRunConfig(max_model_calls=2))

    result = await agent.run("try removed tool")

    assert result.stop_reason == StopReason.SUCCESS
    tool_messages = [message for message in agent.session.messages() if message.get("role") == "tool"]
    assert tool_messages
    assert "Unknown tool: spawn_parallel_subagents" in tool_messages[-1]["content"]

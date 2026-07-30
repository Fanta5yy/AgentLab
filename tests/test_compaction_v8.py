from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from agentlab.core.agent import CodingAgent
from agentlab.core.compaction.budget import CompactionBudget
from agentlab.core.compaction.micro import MicroCompactor
from agentlab.core.models import AgentRunConfig
from agentlab.hooks import HookResult
from agentlab.permissions import PermissionMode
from agentlab.providers.base import ProviderResponse
from agentlab.providers.deepseek import _usage_from_response
from agentlab.session_runtime import SessionRuntime
from agentlab.tools import create_default_registry
from tests.conftest import FakeProvider, FakeTurn


async def _approve(*_args: object):
    from agentlab.core.models import ApprovalDecision

    return ApprovalDecision.approve()


async def _emit(*_args: object) -> None:
    return None


def make_agent(
    tmp_path: Path,
    provider: FakeProvider,
    *,
    session: SessionRuntime | None = None,
    run_config: AgentRunConfig | None = None,
    hooks: list[object] | None = None,
) -> CodingAgent:
    return CodingAgent(
        cwd=tmp_path,
        model="fake-model",
        provider=provider,
        registry=create_default_registry(tmp_path),
        session=session or SessionRuntime(tmp_path),
        permission_mode=PermissionMode.DEFAULT,
        approve=_approve,
        emit=_emit,
        run_config=run_config,
        hooks=hooks,
    )


def test_budget_uses_effective_window_and_buffer_thresholds() -> None:
    budget = CompactionBudget.from_config(200_000, AgentRunConfig(), model_max_output_tokens=32_000)

    assert budget.summary_reserved_tokens == 20_000
    assert budget.effective_context_tokens == 180_000
    assert budget.auto_compact_tokens == 167_000
    assert budget.warning_tokens == 147_000
    assert budget.blocking_tokens == 177_000


def test_budget_ratio_override_is_explicit() -> None:
    config = AgentRunConfig(compact_trigger_ratio=0.5)
    budget = CompactionBudget.from_config(100_000, config, model_max_output_tokens=0)

    assert budget.effective_context_tokens == 80_000
    assert budget.auto_compact_tokens == 40_000


def test_microcompact_keeps_recent_results_and_preserves_tool_call_link() -> None:
    messages = [
        {
            "id": "assistant-1",
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "call-1", "function": {"name": "read_file", "arguments": "{}"}}],
        },
        {
            "id": "tool-1",
            "role": "tool",
            "name": "read_file",
            "tool_call_id": "call-1",
            "content": "first result\n" + "x" * 400,
            "metadata": {"artifact_ref": "artifacts/first"},
        },
        {
            "id": "tool-2",
            "role": "tool",
            "name": "read_file",
            "tool_call_id": "call-2",
            "content": "recent result",
        },
    ]

    result = MicroCompactor(AgentRunConfig(microcompact_keep_recent=1)).select(messages)

    assert result.cleared_message_ids == ["tool-1"]
    assert result.cleared_tool_call_ids == ["call-1"]
    assert result.tokens_freed > 0
    card = MicroCompactor.index_card(messages[1])
    assert '"tool_call_id": "call-1"' in card
    assert '"artifact_ref": "artifacts/first"' in card


def test_microcompact_whitelist_and_time_gate() -> None:
    now = datetime.now(timezone.utc)
    messages = [
        {"id": "a", "role": "assistant", "content": "old", "created_at": (now - timedelta(minutes=61)).isoformat()},
        {"id": "t1", "role": "tool", "name": "read_file", "tool_call_id": "c1", "content": "one"},
        {"id": "t2", "role": "tool", "name": "read_file", "tool_call_id": "c2", "content": "two"},
        {"id": "t3", "role": "tool", "name": "unrelated", "tool_call_id": "c3", "content": "three"},
    ]
    disabled = MicroCompactor(AgentRunConfig(microcompact_keep_recent=1)).select(messages, now=now)
    enabled = MicroCompactor(
        AgentRunConfig(microcompact_keep_recent=1, time_based_microcompact_enabled=True)
    ).select(messages, now=now)
    fresh = MicroCompactor(
        AgentRunConfig(microcompact_keep_recent=1, time_based_microcompact_enabled=True)
    ).select(messages, now=now - timedelta(minutes=60))

    assert disabled.cleared_message_ids == ["t1"]
    assert enabled.reason == "time"
    assert enabled.cleared_message_ids == ["t1"]
    assert fresh.cleared_message_ids == []


@pytest.mark.asyncio
async def test_pre_model_microcompact_persists_index_cards_without_full_compact(tmp_path: Path) -> None:
    provider = FakeProvider([FakeTurn(content="done")])
    session = SessionRuntime(tmp_path)
    config = AgentRunConfig(microcompact_keep_recent=5, context_window_chars=400_000)
    agent = make_agent(tmp_path, provider, session=session, run_config=config)
    for index in range(7):
        session.append_message(
            {
                "role": "tool",
                "name": "read_file",
                "tool_call_id": f"call-{index}",
                "content": f"status=ok {index}\n" + "x" * 800,
            }
        )

    result = await agent.run("continue")

    assert result.final_text == "done"
    assert session.latest_compaction() is None
    micro = session.list_microcompactions()
    assert len(micro) == 1
    assert len(micro[0]["cleared_message_ids"]) == 2
    tools = [item for item in provider.requests[0]["messages"] if item.get("role") == "tool"]
    assert sum(str(item["content"]).startswith("context_cleared_tool_result=") for item in tools) == 2
    assert "status=ok 6" in str(tools[-1]["content"])


@pytest.mark.asyncio
async def test_full_compact_uses_tool_free_model_summary_and_v9_boundary(tmp_path: Path) -> None:
    summary = "## Primary Request and Intent\n- Continue the task.\n## Next Steps\n- Run tests."
    provider = FakeProvider([FakeTurn(content=summary), FakeTurn(content="done")])
    session = SessionRuntime(tmp_path)
    agent = make_agent(
        tmp_path,
        provider,
        session=session,
        run_config=AgentRunConfig(context_window_chars=120, compact_trigger_ratio=0.1),
    )
    emitted: list[tuple[str, dict]] = []

    async def capture(event: str, payload: dict) -> None:
        emitted.append((event, payload))

    agent.emit = capture
    session.append_message({"role": "user", "content": "old " * 800})
    session.append_message({"role": "assistant", "content": "old work"})

    result = await agent.run("continue")

    assert result.final_text == "done"
    assert provider.requests[0]["tools"] == []
    assert "Create a detailed handoff summary" in provider.requests[0]["messages"][-1]["content"]
    assert provider.requests[1]["tools"]
    compact = session.latest_compaction()
    assert compact is not None
    assert compact.strategy == "model_summary"
    assert compact.initiation == "auto"
    assert compact.cause == "proactive"
    assert compact.phase == "pre_model"
    assert compact.summary == summary
    assert compact.summary_message_id
    assert compact.active_projection == [{"kind": "summary", "summary_message_id": compact.summary_message_id}]
    assert compact.messages_summarized == len(compact.source_message_ids)
    assert compact.duration_ms >= 0
    assert compact.effective_context_window_tokens > 0
    context_compacted = next(payload for event, payload in emitted if event == "context_compacted")
    assert context_compacted["duration_ms"] == compact.duration_ms
    assert context_compacted["effective_context_window_tokens"] == compact.effective_context_window_tokens
    assert "replaced_history" not in context_compacted


@pytest.mark.asyncio
async def test_summary_failure_leaves_active_history_and_boundary_unchanged(tmp_path: Path) -> None:
    provider = FakeProvider([FakeTurn(content="")])
    session = SessionRuntime(tmp_path)
    agent = make_agent(
        tmp_path,
        provider,
        session=session,
        run_config=AgentRunConfig(context_window_chars=120, compact_trigger_ratio=0.1),
    )
    old = session.append_message({"role": "user", "content": "old " * 800})
    session.append_message({"role": "assistant", "content": "old work"})

    result = await agent.run("continue")

    assert result.stop_reason.value == "error"
    assert session.latest_compaction() is None
    assert any(item.get("id") == old.payload["id"] for item in session.messages())
    assert any(event.event == "compact_failed" for event in session.load_runtime_events())


def test_v9_projection_uses_explicit_summary_and_suffix_and_keeps_audit(tmp_path: Path) -> None:
    session = SessionRuntime(tmp_path)
    first = session.append_message({"role": "user", "content": "first"})
    kept = session.append_message({"role": "assistant", "content": "keep"})
    session.append_compaction(
        {
            "summary": "summary one",
            "source_message_ids": [first.payload["id"]],
            "summary_message_id": "summary-1",
            "summary_message": "summary message",
            "direction": "up_to",
            "active_projection": [
                {"kind": "summary", "summary_message_id": "summary-1"},
                {"kind": "message", "message_id": kept.payload["id"]},
            ],
            "preserved_suffix_message_ids": [kept.payload["id"]],
        }
    )
    next_message = session.append_message({"role": "user", "content": "next"})

    assert [message["content"] for message in session.active_messages_after_compaction()] == ["summary message", "keep", "next"]
    compact = session.latest_compaction()
    assert compact is not None
    assert compact.preserved_suffix_message_ids == [kept.payload["id"]]
    assert next_message.payload["id"] not in compact.source_message_ids
    assert len(session.reader.read_all()) > len(session.reader.active_entries())


class CompactHook:
    def __init__(self, *, fail_pre: bool = False) -> None:
        self.fail_pre = fail_pre
        self.calls: list[str] = []

    async def pre_compact(self, _context, _request):
        self.calls.append("pre")
        if self.fail_pre:
            raise RuntimeError("pre hook failed")
        return HookResult(injections=[{"content": "retain hook constraint"}], metadata={"pre": True})

    async def post_compact(self, _context, _request):
        self.calls.append("post")
        return HookResult(
            injections=[{"role": "system", "content": "post hook context"}],
            metadata={"post": True},
            usage={"calls": 1},
        )

    async def session_start_after_compact(self, _context, _request):
        self.calls.append("start")
        return HookResult(metadata={"start": True})


@pytest.mark.asyncio
async def test_hooks_restore_metadata_and_pre_failure_semantics(tmp_path: Path) -> None:
    session = SessionRuntime(tmp_path)
    session.append_message({"role": "user", "content": "old request"})
    session.append_message({"role": "assistant", "content": "old answer"})
    session.append_message({"role": "user", "content": "current request"})
    hook = CompactHook()
    agent = make_agent(
        tmp_path,
        FakeProvider([FakeTurn(content="## Primary Request and Intent\n- old")]),
        session=session,
        run_config=AgentRunConfig(),
        hooks=[hook],
    )

    await agent.compact_now()

    assert hook.calls == ["pre", "post", "start"]
    assert not any(message.get("content") == "post hook context" for message in session.messages())
    assert any(message.get("content") == "post hook context" for message in agent.context.build_messages())
    restore = [entry for entry in session.reader.read_all() if entry.type == "session_metadata" and entry.payload.get("kind") == "compact_restore"]
    assert restore[-1].payload["metadata"]["post_compact"]["post"] is True

    failing_session = SessionRuntime(tmp_path / "failing")
    failing_session.append_message({"role": "user", "content": "one"})
    failing_session.append_message({"role": "assistant", "content": "two"})
    failing_session.append_message({"role": "user", "content": "three"})
    failing = make_agent(
        tmp_path / "failing",
        FakeProvider([FakeTurn(content="should not be used")]),
        session=failing_session,
        run_config=AgentRunConfig(),
        hooks=[CompactHook(fail_pre=True)],
    )
    with pytest.raises(RuntimeError, match="pre hook failed"):
        await failing.compact_now()
    assert failing_session.latest_compaction() is None


class EmptySummaryProvider(FakeProvider):
    async def complete(self, messages, tools, model):
        self.requests.append({"messages": messages, "tools": tools, "model": model})
        return ProviderResponse("", [])


@pytest.mark.asyncio
async def test_three_auto_compact_failures_open_durable_circuit_breaker(tmp_path: Path) -> None:
    session = SessionRuntime(tmp_path)
    session.append_message({"role": "user", "content": "first"})
    session.append_message({"role": "assistant", "content": "second"})
    session.append_message({"role": "user", "content": "third"})
    agent = make_agent(
        tmp_path,
        EmptySummaryProvider([]),
        session=session,
        run_config=AgentRunConfig(max_compaction_failures=3),
    )
    agent._active_run_id = "circuit-run"

    for _ in range(3):
        with pytest.raises(RuntimeError, match="empty content"):
            await agent._compact_context(focus="", initiation="auto", cause="proactive", phase="pre_model")
    with pytest.raises(RuntimeError, match="circuit breaker"):
        await agent._compact_context(focus="", initiation="auto", cause="proactive", phase="pre_model")

    assert session.consecutive_auto_compaction_failures() == 3
    assert any(event.event == "compact_circuit_breaker" for event in session.load_runtime_events())


def test_deepseek_cache_usage_accepts_object_and_mapping() -> None:
    object_response = type("Response", (), {"usage": type("Usage", (), {"prompt_tokens": 10, "completion_tokens": 3, "prompt_cache_hit_tokens": 7, "prompt_cache_miss_tokens": 3})()})()
    mapping_response = type("Response", (), {"usage": {"prompt_tokens": 12, "completion_tokens": 4, "prompt_cache_hit_tokens": 8, "prompt_cache_miss_tokens": 4}})()

    object_usage = _usage_from_response(object_response)
    mapping_usage = _usage_from_response(mapping_response)
    assert object_usage is not None and (object_usage.cache_hit_tokens, object_usage.cache_miss_tokens) == (7, 3)
    assert mapping_usage is not None and (mapping_usage.cache_hit_tokens, mapping_usage.cache_miss_tokens) == (8, 4)

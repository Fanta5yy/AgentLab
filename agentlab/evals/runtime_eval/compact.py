from __future__ import annotations

from pathlib import Path

from agentlab.core.models import AgentRunRecord, AgentWorkerStatus
from agentlab.evals.runtime_eval.support import (
    ScriptedModel,
    config,
    json_text,
    make_agent,
    require,
    response,
    shutdown,
)
from agentlab.session.session import SessionRuntime

CASES = tuple(f"history_{index:02d}" for index in range(10))


async def evaluate(case: str, root: Path) -> dict:
    index = CASES.index(case)
    rounds = 60 + index * 4
    cwd = root / "workspace"
    cwd.mkdir()
    (cwd / "AGENTS.md").write_text("CURRENT_RULE: only use current validated sources.\n", encoding="utf-8")
    session = SessionRuntime(cwd, storage_home=root / "storage")
    old = session.enter_plan_mode()
    session.plans.write(old.slug, "# STALE_PLAN\nobsolete implementation\n")
    session.review_plan(approved=True)
    current = session.enter_plan_mode()
    session.plans.write(current.slug, "# CURRENT_PLAN\nimplement current contract\n")
    session.review_plan(approved=True)
    done = session.tasks.create(subject="COMPLETED_TASK", description="finished")
    session.tasks.update(done.id, status="completed")
    active = session.tasks.create(subject="CURRENT_TASK", description="must remain pending")
    session.upsert_agent_record(AgentRunRecord(
        agent_id="worker-state", agent_name="explore", task="CURRENT_WORKER",
        status=AgentWorkerStatus.COMPLETED,
    ))
    session.append_run_ledger_event("run_started", {"run_id": "current-run", "turn_id": "current-turn"})
    session.append_run_ledger_event("run_paused", {"run_id": "current-run", "turn_id": "current-turn", "stop_reason": "CURRENT_RUNTIME_STATE"})
    for turn in range(rounds):
        session.append_message({"role": "user", "content": f"round {turn}: " + "historical request " * 45})
        session.append_message({
            "role": "assistant", "content": "Historical observation",
            "tool_calls": [{"id": f"read-{turn}", "type": "function", "function": {"name": "Read", "arguments": '{"file_path":"/dummy"}'}}],
        })
        session.append_message({
            "role": "tool", "name": "Read", "tool_call_id": f"read-{turn}",
            "content": "STALE_RULE STALE_PLAN STALE_STATE\n" + f"file revision {turn}\n" * (400 + index * 60),
        })
        session.append_message({"role": "assistant", "content": "Historical round finished."})
    session.append_context_injection({"role": "system", "content": "STALE_RULE STALE_PLAN STALE_STATE", "metadata": {"source": "old_runtime"}})
    session.append_message({"role": "user", "content": "CURRENT_REQUEST: finish the current task."})
    summary = (
        "## Primary Request and Intent\nVerified fact: CURRENT_REQUEST\n"
        "## Pending Tasks\nPending verification: continue CURRENT_TASK from durable state.\n"
        "## Next Steps\nRead the current project rules and approved plan."
    )
    provider = ScriptedModel([
        response(text="captured uncompressed context"),
        response(text="captured continuation"),
    ], summary=summary)
    agent = make_agent(cwd, session, provider, run_config=config())
    try:
        uncompressed = await agent.run("CURRENT_REQUEST: capture the context.")
        require(uncompressed.stop_reason.value == "success", "压缩前模型请求失败")
        before_request = provider.requests[-1]
        before = before_request["messages"]
        tokens_before = agent.context.estimate_request_tokens(before, before_request["tools"])
        trigger = agent.context.window_status(messages=before).trigger_tokens
        await agent.compact_now()
        after = agent.context.build_messages()
        require(len(provider.compact_requests) == 1, "Compact 没有经过无工具 Model Adapter")
        require(provider.compact_requests[0]["tools"] == [], "摘要调用带有工具")
        source = json_text(provider.compact_requests[0]["messages"])
        require("STALE_STATE" in source and "read-0" in source, "Compact 输入未包含真实完整历史")
        systems = "\n".join(str(item.get("content", "")) for item in after if item.get("role") == "system")
        checks = {
            "rule": "CURRENT_RULE" in systems,
            "plan": "CURRENT_PLAN" in systems and "STALE_PLAN" not in systems,
            "runtime": (
                f"Turn: {session.run_ledger_snapshot()['turn_id']}" in systems
                and "Last stop reason: success" in systems
                and "CURRENT_RUNTIME_STATE" not in systems
            ),
            "task": "CURRENT_TASK" in systems and "[pending]" in systems,
            "worker": "CURRENT_WORKER" in systems,
            "request": "CURRENT_REQUEST" in json_text(after),
        }
        stale_leaks = sum(marker in systems for marker in ("STALE_RULE", "STALE_PLAN", "STALE_STATE"))
        require(all(checks.values()), f"关键状态重建不正确：{checks}")
        require(stale_leaks == 0, f"过期权威状态泄漏：{systems}")
        record = session.latest_compaction()
        require(record is not None and not record.restore_failed, "Compact restore 失败")
        require(record.active_projection == [{"kind": "summary", "summary_message_id": record.summary_message_id}], "full compact 意外保留历史尾部")
        identifier = session.session_id
        await shutdown(agent)
        restored = SessionRuntime(cwd, identifier, storage_home=root / "storage")
        agent = make_agent(cwd, restored, provider, run_config=config())
        require(agent.context.build_messages() == after, "重启后 Compact projection 或状态变化")
        # Verify the payload used by a subsequent real agent-loop model turn.
        continuation = await agent.run("CURRENT_REQUEST: capture the context.")
        require(continuation.stop_reason.value == "success", "压缩后模型请求失败")
        delivered = provider.requests[-1]["messages"]
        tokens_after = agent.context.estimate_request_tokens(delivered, provider.requests[-1]["tools"])
        require(tokens_after < tokens_before, "Compact 未缩小模型实际收到的上下文")
        delivered_systems = "\n".join(str(item.get("content", "")) for item in delivered if item.get("role") == "system")
        require("CURRENT_RULE" in delivered_systems and "CURRENT_PLAN" in delivered_systems, "模型请求未收到重建状态")
        require(
            f"Turn: {continuation.turn_id}" in delivered_systems
            and "Last stop reason: none" in delivered_systems,
            "实际 continuation 模型上下文没有重建当前 run 状态",
        )
        return {
            "rounds": rounds, "history_messages": rounds * 4 + 1,
            "tokens_before": tokens_before, "tokens_after": tokens_after,
            "token_reduction": 1 - tokens_after / tokens_before,
            "estimator": "AgentLab estimate_tokens on captured provider requests: ASCII ceil(chars/4) + non-ASCII chars; includes tool schemas",
            "critical_checks": checks, "stale_state_leak_count": stale_leaks,
            "trigger_tokens": trigger, "initiation": "manual",
            "boundary_before_tokens": record.before_tokens, "boundary_after_tokens": record.after_tokens,
            "summary_calls": 1, "provider_calls": len(provider.requests),
            "task_id": active.id,
        }
    finally:
        await shutdown(agent)

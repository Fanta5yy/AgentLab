"""Verify completion, explain pauses and close the run ledger."""

from __future__ import annotations

from typing import TYPE_CHECKING

from agentlab.core import tool_feedback
from agentlab.core.budget import BudgetDecision
from agentlab.core.models import AgentRunResult, RunState, RunStatus, StopReason, UsageInfo
from agentlab.core.verification import RunEvidence, VerificationDecision, append_web_failure_disclosure
from agentlab.providers.base import ToolCall
from agentlab.tools import ToolStatus

if TYPE_CHECKING:
    from agentlab.core.agent import CodingAgent


async def verify_stop(
    agent: CodingAgent,
    *,
    run_id: str,
    run_state: RunState,
    user_text: str,
    candidate_final: str,
    model_calls: int,
    verifications: int,
    tool_steps: int,
    usage: UsageInfo,
) -> VerificationDecision:
    payload = {
        "candidate_final": candidate_final,
        "model_calls": model_calls,
        "verifications": verifications,
        "tool_steps": tool_steps,
    }
    await agent._emit_event("verification_started", run_state, payload)
    warning = ""
    if not agent._reserve_auxiliary_model_call():
        decision = VerificationDecision(
            status="blocked",
            reason="Auxiliary model-call budget reached before verification.",
            final_text="Paused because verification budget was exhausted.",
            next_action="Resume with focused guidance or increase the auxiliary model-call budget.",
        )
        raw = ""
    else:
        try:
            agent._active_auxiliary_attempts = 0
            decision, verification_usage, raw = await agent.run_verifier.verify(
                objective=user_text,
                candidate_final=candidate_final,
                model_calls=model_calls,
                max_model_calls=agent.max_model_calls,
                tool_steps=tool_steps,
                max_tool_steps=agent.max_tool_steps,
                evidence=RunEvidence(web_failures=tool_feedback.unrecovered_web_failures(agent)),
                attempt_callback=agent._provider_attempt_callback(run_state, "verification"),
            )
            usage.merge(verification_usage)
            auxiliary_budget = agent._record_auxiliary_usage(usage, verification_usage)
            agent._refresh_budget_usage(usage, model_calls)
            if auxiliary_budget is not None and not auxiliary_budget.allowed:
                decision = VerificationDecision(
                    status="continue",
                    reason=auxiliary_budget.reason,
                    final_text=candidate_final,
                    next_action="Resume the session with a larger explicit budget or continue without the optional verifier.",
                )
        except Exception as exc:
            warning = str(exc)
            decision = agent.run_verifier.fallback(candidate_final=candidate_final, error=warning)
            raw = ""
    await agent._emit_event(
        "verification_finished",
        run_state,
        {
            **payload,
            "status": decision.status,
            "reason": decision.reason,
            "final_text": decision.final_text,
            "next_action": decision.next_action,
            "warning": warning,
            "raw": raw,
            "usage": usage.to_dict(),
        },
    )
    return decision


async def emit_verification_skipped(
    agent: CodingAgent,
    run_state: RunState,
    gate: object,
    *,
    model_calls: int,
    verifications: int,
    tool_steps: int,
) -> None:
    await agent._emit_event(
        "verification_skipped",
        run_state,
        {
            "reason": str(getattr(gate, "reason", "")),
            "action": str(getattr(gate, "action", "")),
            "next_action": str(getattr(gate, "next_action", "")),
            "mode": agent.run_config.verification_mode,
            "model_calls": model_calls,
            "verifications": verifications,
            "tool_steps": tool_steps,
        },
    )


async def finish_run(
    agent: CodingAgent, run_state: RunState, final_text: str, tool_steps: int, usage: UsageInfo
) -> AgentRunResult:
    final_text = append_web_failure_disclosure(final_text, tool_feedback.unrecovered_web_failures(agent))
    await run_configured_verifications(agent, run_state)
    run_diff = agent.session.latest_run_diff()
    if run_diff is not None and run_diff.get("run_id") == run_state.run_id:
        await agent._emit_event("run_diff_ready", run_state, run_diff)
    agent._refresh_budget_usage(usage, run_state.model_calls)
    run_state.status = RunStatus.FINISHED
    run_state.final_text = final_text
    run_state.tool_steps = tool_steps
    run_state.stop_reason = StopReason.SUCCESS
    run_state.usage = usage
    await agent._emit_event(
        "run_finished",
        run_state,
        {
            "final_text": final_text,
            "tool_steps": tool_steps,
            "model_calls": run_state.model_calls,
            "verifications": run_state.verifications,
            "stop_reason": StopReason.SUCCESS.value,
            "usage": usage.to_dict(),
        },
    )
    agent.session.writer.flush()
    return AgentRunResult(
        final_text,
        tool_steps,
        run_state.model_calls,
        run_state.verifications,
        StopReason.SUCCESS,
        usage,
        turn_id=agent._active_turn_id,
        run_ids=(run_state.run_id,),
        continuation_count=agent._active_budget_continuations,
    )


def stop_reason_for_budget(decision: BudgetDecision) -> StopReason:
    if decision.kind == "measurement_unavailable":
        return StopReason.BUDGET_MEASUREMENT_UNAVAILABLE
    if decision.metric == "max_tool_steps":
        return StopReason.PAUSED_TOOL_BUDGET
    if decision.metric in {"max_turns", "max_provider_calls"}:
        return StopReason.PAUSED_MODEL_BUDGET
    if decision.metric in {"max_input_tokens", "max_output_tokens", "max_total_tokens"}:
        return StopReason.PAUSED_TOKEN_BUDGET
    if decision.metric == "max_cost_usd":
        return StopReason.PAUSED_COST_BUDGET
    if decision.metric == "max_wall_seconds":
        return StopReason.PAUSED_TIME_BUDGET
    if decision.kind == "backstop" and decision.metric == "no_progress_windows":
        return StopReason.PAUSED_NO_PROGRESS
    if decision.kind == "backstop":
        return StopReason.PAUSED_RUN_BACKSTOP
    return StopReason.PAUSED_MODEL_BUDGET


async def pause_for_budget_decision(
    agent: CodingAgent,
    run_state: RunState,
    decision: BudgetDecision,
    tool_steps: int,
    usage: UsageInfo,
) -> AgentRunResult:
    stop_reason = stop_reason_for_budget(decision)
    paused = VerificationDecision(
        status="continue",
        reason=decision.reason,
        final_text="",
        next_action="Resume the session from the latest durable state or provide a smaller next step.",
    )
    return await pause_run(agent, run_state, paused, stop_reason, tool_steps, usage)


async def pause_run(
    agent: CodingAgent,
    run_state: RunState,
    decision: VerificationDecision,
    stop_reason: StopReason,
    tool_steps: int,
    usage: UsageInfo,
) -> AgentRunResult:
    pause_text = agent.run_verifier.pause_message(decision, reason=stop_reason.value)
    agent.session.append_message(
        {
            "role": "system",
            "content": f"AgentLab paused this run. Stop reason: {stop_reason.value}\n\n{pause_text}",
            "metadata": {"synthetic": True, "source": "run_pause", "stop_reason": stop_reason.value},
        }
    )
    run_state.status = RunStatus.PAUSED
    run_state.final_text = pause_text
    run_state.tool_steps = tool_steps
    run_state.stop_reason = stop_reason
    agent._refresh_budget_usage(usage, run_state.model_calls)
    run_state.usage = usage
    await agent._emit_event(
        "run_paused",
        run_state,
        {
            "final_text": pause_text,
            "reason": decision.reason,
            "next_action": decision.next_action,
            "tool_steps": tool_steps,
            "model_calls": run_state.model_calls,
            "verifications": run_state.verifications,
            "stop_reason": stop_reason.value,
            "usage": usage.to_dict(),
        },
    )
    agent.session.writer.flush()
    return AgentRunResult(
        pause_text,
        tool_steps,
        run_state.model_calls,
        run_state.verifications,
        stop_reason,
        usage,
        turn_id=agent._active_turn_id,
        run_ids=(run_state.run_id,),
        continuation_count=agent._active_budget_continuations,
    )


async def run_configured_verifications(agent: CodingAgent, run_state: RunState) -> None:
    """Run configured tests after commits with source writes denied by Seatbelt.

    Verification is evidence, not a delayed approval gate: a failure is
    recorded and shown to the user but never discards an already committed
    transaction.
    """

    for index, command in enumerate(agent.run_config.verification_commands):
        command = str(command).strip()
        if not command:
            continue
        tool_call = ToolCall(
            id=f"verification-{run_state.run_id[:8]}-{index}",
            name="Bash",
            arguments={
                "command": command,
                "description": "Run configured verification after workspace transactions",
            },
        )
        step, _decision, _outcome = agent.executor.plan(run_state.run_id, tool_call)
        payload = {
            "tool_call_id": tool_call.id,
            "name": tool_call.name,
            "arguments": tool_call.arguments,
            "decision": "allow",
            "metadata": {**step.metadata, "verification_command": True},
            "model_call": run_state.model_calls,
            "tool_index": index,
            "verification_command": True,
        }
        await agent._emit_event("verification_started", run_state, {"command": command, "index": index})
        await agent._emit_event("tool_requested", run_state, payload)
        await agent._emit_event("tool_started", run_state, payload)
        result = await agent.executor.execute(step, tool_call, verification_command=True)
        await agent._emit_event(
            "tool_finished",
            run_state,
            {
                **payload,
                "result": result.content,
                "status": result.status.value,
                "metadata": result.metadata,
                "duration_ms": step.duration_ms,
                "error_type": step.error_type,
            },
        )
        agent.session.append_message(
            {
                "role": "tool",
                "tool_call_id": tool_call.id,
                "name": tool_call.name,
                "content": result.to_model_content(),
                "metadata": {**result.metadata, "verification_command": True},
            }
        )
        await agent._emit_event(
            "verification_finished",
            run_state,
            {
                "command": command,
                "index": index,
                "status": result.status.value,
                "error": result.content if result.status != ToolStatus.OK else "",
            },
        )

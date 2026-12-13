"""Drive one agent run: request, tool batch or stop, and terminal events."""

from __future__ import annotations

import asyncio
import json
from time import monotonic
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from agentlab.core import context_control, stop, streaming, tool_batch
from agentlab.core.budget import BudgetDecision, RunUsageLedger
from agentlab.core.models import (
    AgentRunResult,
    RunState,
    RunStatus,
    StopReason,
    UsageInfo,
)
from agentlab.core.verification import VerificationDecision
from agentlab.providers.base import ProviderDeadlineExceeded, ProviderEvent, ProviderRetryExhausted, ToolCall

if TYPE_CHECKING:
    from agentlab.core.agent import CodingAgent


async def run(
    agent: CodingAgent,
    user_text: str,
    *,
    display_text: str | None = None,
    background_notification: dict[str, Any] | None = None,
    message_metadata: dict[str, Any] | None = None,
    budget_ledger: RunUsageLedger | None = None,
) -> AgentRunResult:
    is_background_notification = background_notification is not None
    visible_user_text = (
        "" if is_background_notification else (display_text if display_text is not None else user_text).strip()
    )
    run_metadata = dict(message_metadata or {})
    turn_id = str(run_metadata.get("turn_id") or f"turn-{uuid4().hex[:12]}")
    run_id = uuid4().hex
    run_state = RunState(run_id=run_id, user_text=visible_user_text, status=RunStatus.STARTED)
    agent._active_turn_id = turn_id
    agent._active_budget_ledger = budget_ledger or RunUsageLedger(
        policy=agent.run_config.budget_policy,
        backstop=agent.run_config.backstop_policy,
    )
    # The main agent edits the actual workspace. Candidate worktrees remain
    # a background-subagent isolation detail only.
    agent._active_sandbox = None
    agent.executor.sandbox = None
    agent._cancel_requested = False
    agent._active_user_text = user_text
    agent._active_run_id = run_id
    agent._active_auxiliary_model_calls = 0
    agent._active_budget_continuations = 0
    agent._active_progress_evidence = []
    agent._active_compaction_failures = 0
    agent._active_compact_prompt_instructions = ""
    agent._active_stream_content = ""
    agent._active_provider_attempts = 0
    agent._active_provider_duration_ms = 0
    agent._active_auxiliary_attempts = 0
    agent._active_web_failures.clear()
    agent._last_compaction_usage: UsageInfo | None = None
    agent._last_compaction_attempts = 0
    agent._last_compaction_duration_ms = 0
    checkpoint_id = ""
    run_metadata["turn_id"] = turn_id
    run_metadata["run_id"] = run_id
    await agent._emit_event(
        "run_started",
        run_state,
        {
            "user_text": visible_user_text,
            "model": agent.model,
            "internal_notification": is_background_notification,
            "parent_run_id": str(run_metadata.get("parent_run_id") or ""),
            "continuation_index": int(run_metadata.get("continuation_index") or 0),
            "trigger": str(run_metadata.get("source") or "user"),
            "budget_policy": agent.run_config.budget_policy.to_dict() if agent.run_config.budget_policy else None,
            "backstop_policy": {
                "max_wall_seconds": agent.run_config.backstop_policy.max_wall_seconds,
                "progress_check_turns": agent.run_config.backstop_policy.progress_check_turns,
                "progress_check_tool_steps": agent.run_config.backstop_policy.progress_check_tool_steps,
                "progress_check_interval_seconds": agent.run_config.backstop_policy.progress_check_interval_seconds,
                "max_no_progress_windows": agent.run_config.backstop_policy.max_no_progress_windows,
            },
        },
    )
    if is_background_notification:
        agent.session.append_message(
            {
                "role": "system",
                "content": json.dumps(background_notification, ensure_ascii=False),
                "metadata": {"synthetic": True, "source": "background_agent_notification"},
            }
        )
    else:
        if visible_user_text != user_text:
            run_metadata["display_text"] = visible_user_text
        user_message = agent.session.append_message({"role": "user", "content": user_text, "metadata": run_metadata})
        checkpoint = agent.session.create_checkpoint(user_message, permission_mode=agent.permission_mode.value)
        checkpoint_id = checkpoint.checkpoint_id
        await agent._emit_event(
            "checkpoint_created",
            run_state,
            {
                "checkpoint_id": checkpoint.checkpoint_id,
                "message_id": checkpoint.message_id,
                "permission_mode": checkpoint.permission_mode,
            },
        )
    model_calls = 0
    verifications = 0
    verify_continuations = 0
    stop_guard_continuations = 0
    has_verifier_continuation = False
    usage = UsageInfo()
    tool_state = tool_batch.ToolBatchState()
    protocol_error_count = 0
    forced_agent_call: ToolCall | None = None
    forced_agent_tool_call_id = ""
    if not is_background_notification and run_metadata.get("agent_mention"):
        agent_name = str(run_metadata.get("agent_mention") or "").strip()
        agent_prompt = str(run_metadata.get("agent_prompt") or visible_user_text).strip()
        if agent_name and agent_prompt:
            forced_agent_tool_call_id = f"mention-{uuid4().hex[:12]}"
            forced_agent_call = ToolCall(
                id=forced_agent_tool_call_id,
                name="Agent",
                arguments={
                    "prompt": agent_prompt,
                    "description": str(run_metadata.get("agent_description") or ""),
                    "subagent_type": agent_name,
                    "run_in_background": False,
                },
            )

    try:
        await agent._preload_mcp_always_load()
        while True:
            agent._raise_if_cancelled()
            if agent._active_budget_ledger is not None:
                decision = agent._active_budget_ledger.check(next_model_turns=1)
                if not decision.allowed:
                    return await stop.pause_for_budget_decision(agent, run_state, decision, run_state.tool_steps, usage)
            model_calls += 1
            run_state.status = RunStatus.MODEL_STARTED
            run_state.model_calls = model_calls
            run_state.verifications = verifications
            agent._refresh_budget_usage(usage, model_calls)
            await agent._emit_event(
                "model_started",
                run_state,
                {"user_text": visible_user_text, "model_call": model_calls, "model": agent.model},
            )
            model_started_at = monotonic()
            compactions_before = len(agent.session.list_compactions())
            messages = await context_control.messages_for_model(
                agent, run_id, run_state, usage, initiation="auto", cause="proactive", phase="pre_model"
            )
            if await agent._drain_pending_steers(run_state):
                messages = agent.context.build_messages()
            context_status = context_control.request_context_status(agent, messages)
            await agent._emit_event(
                "model_context_prepared",
                run_state,
                {
                    "model_call": model_calls,
                    "estimated_input_tokens": context_status.active_tokens,
                    "context_window_tokens": context_status.context_window_tokens,
                    "remaining_tokens": context_status.remaining_tokens,
                    "compact_trigger_tokens": context_status.trigger_tokens,
                    "tool_schema_tokens": agent.context.estimate_request_tokens(
                        [], agent.registry.schemas(agent.permission_mode, run_config=agent.run_config)
                    ),
                    "compacted_for_request": len(agent.session.list_compactions()) > compactions_before,
                    **agent.context.prompt_diagnostics(),
                },
            )
            agent._raise_if_cancelled()
            try:
                if forced_agent_call is not None:
                    provider_event = ProviderEvent(
                        "message_done",
                        tool_calls=[forced_agent_call],
                    )
                    forced_agent_call = None
                else:
                    provider_event = await streaming.consume_with_context_retry(
                        agent,
                        run_id,
                        run_state,
                        messages,
                        usage,
                        tools_enabled=True,
                    )
            except Exception:
                raise
            agent._raise_if_cancelled()
            await agent._emit_event(
                "model_completed",
                run_state,
                {
                    "model_call": model_calls,
                    "duration_ms": max(0, round((monotonic() - model_started_at) * 1000)),
                },
            )
            usage.merge(provider_event.usage)
            usage.merge(context_control.request_context_status(agent, messages).usage())
            attempts = max(1, agent._active_provider_attempts or 1)
            usage.provider_attempts = (usage.provider_attempts or 0) + attempts
            usage.retry_attempts = (usage.retry_attempts or 0) + max(0, attempts - 1)
            usage.wall_time_ms = (usage.wall_time_ms or 0) + max(0, agent._active_provider_duration_ms)
            budget_decision = None
            if agent._active_budget_ledger is not None:
                budget_decision = agent._active_budget_ledger.record_provider_usage(
                    provider_event.usage,
                    model_turn=True,
                    attempts=attempts,
                    retries=max(0, attempts - 1),
                    duration_ms=max(
                        0, agent._active_provider_duration_ms or round((monotonic() - model_started_at) * 1000)
                    ),
                )
            if provider_event.protocol_error:
                protocol_error_count += 1
                agent.session.append_message(
                    {
                        "role": "system",
                        "content": (
                            "The previous model response used an invalid tool-call protocol. Do not repeat its raw "
                            "protocol text. Retry the intended action with the provided tool schema."
                        ),
                        "metadata": {
                            "synthetic": True,
                            "source": "tool_protocol_error",
                            "attempt": protocol_error_count,
                        },
                    }
                )
                await agent._emit_event(
                    "tool_protocol_error",
                    run_state,
                    {"attempt": protocol_error_count, "error": provider_event.protocol_error},
                )
                if protocol_error_count == 1:
                    continue
                return await stop.finish_run(
                    agent,
                    run_state,
                    "The model emitted invalid tool-call syntax twice, so no requested tool action was run.",
                    run_state.tool_steps,
                    usage,
                )
            protocol_error_count = 0
            assistant_content = provider_event.content
            has_tool_calls = bool(provider_event.tool_calls)
            assistant_message = {"role": "assistant", "content": assistant_content}
            if provider_event.native_assistant_fields:
                assistant_message["metadata"] = {
                    "native_assistant_fields": provider_event.native_assistant_fields,
                    "native_provider": getattr(agent.run_config.model_selection, "provider_id", ""),
                    "native_model": getattr(agent.run_config.model_selection, "model_id", agent.model),
                    "native_connection_id": getattr(agent.run_config.model_selection, "native_connection_id", ""),
                }
            if provider_event.thinking and agent.run_config.thinking_enabled:
                # Keep thinking attached to its assistant API round so a
                # partial compact cannot move it away from tool calls.
                assistant_message.setdefault("metadata", {})["thinking"] = provider_event.thinking
            if has_tool_calls:
                assistant_message["tool_calls"] = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
                    }
                    for call in provider_event.tool_calls or []
                ]
            agent.session.append_message(assistant_message)
            agent._active_stream_content = ""

            if provider_event.thinking:
                await agent._emit_event(
                    "thinking_message",
                    run_state,
                    {"content": provider_event.thinking, "model_call": model_calls},
                )

            if assistant_content:
                event_name = "assistant_progress" if has_tool_calls else "assistant_message"
                await agent._emit_event(
                    event_name, run_state, {"content": assistant_content, "model_call": model_calls}
                )

            if budget_decision is not None and not budget_decision.allowed:
                if has_tool_calls:
                    await agent._cancel_tool_batch_for_budget(
                        run_state, provider_event.tool_calls or [], reason=budget_decision.reason
                    )
                return await stop.pause_for_budget_decision(
                    agent, run_state, budget_decision, run_state.tool_steps, usage
                )

            if not has_tool_calls:
                if agent.session.pending_steers(run_state.run_id):
                    await agent._emit_event(
                        "run_continued",
                        run_state,
                        {
                            "reason": "user_steer",
                            "next_action": "Respond to the user's additional guidance.",
                            "model_calls": model_calls,
                            "verifications": verifications,
                            "tool_steps": run_state.tool_steps,
                            "usage": usage.to_dict(),
                        },
                    )
                    continue
                gate = agent.verification_gate.decide(
                    mode=agent.run_config.verification_mode,
                    run_id=run_id,
                    has_verifier_continuation=has_verifier_continuation,
                )
                if gate.action == "finish":
                    await stop.emit_verification_skipped(
                        agent,
                        run_state,
                        gate,
                        model_calls=model_calls,
                        verifications=verifications,
                        tool_steps=run_state.tool_steps,
                    )
                    return await stop.finish_run(agent, run_state, assistant_content, run_state.tool_steps, usage)
                if gate.action == "continue":
                    await stop.emit_verification_skipped(
                        agent,
                        run_state,
                        gate,
                        model_calls=model_calls,
                        verifications=verifications,
                        tool_steps=run_state.tool_steps,
                    )
                    stop_guard_continuations += 1
                    if stop_guard_continuations > agent.run_config.max_stop_guard_continuations:
                        blocked = VerificationDecision(
                            status="blocked",
                            reason=f"Stop gate requested continuation more than {agent.run_config.max_stop_guard_continuations} times.",
                            final_text="Paused because the model repeatedly tried to stop while durable task state was still unfinished.",
                            next_action=gate.next_action,
                        )
                        return await stop.pause_run(
                            agent, run_state, blocked, StopReason.BLOCKED, run_state.tool_steps, usage
                        )
                    agent.session.append_message(
                        {
                            "role": "system",
                            "content": agent.verification_gate.continuation_message(gate),
                            "metadata": {
                                "synthetic": True,
                                "source": "verification_gate",
                                "status": gate.action,
                                "reason": gate.reason,
                            },
                        }
                    )
                    await agent._emit_event(
                        "run_continued",
                        run_state,
                        {
                            "reason": gate.reason,
                            "next_action": gate.next_action,
                            "model_calls": model_calls,
                            "verifications": verifications,
                            "tool_steps": run_state.tool_steps,
                            "usage": usage.to_dict(),
                        },
                    )
                    continue
                verifications += 1
                run_state.verifications = verifications
                decision = await stop.verify_stop(
                    agent,
                    run_id=run_id,
                    run_state=run_state,
                    user_text=user_text,
                    candidate_final=assistant_content,
                    model_calls=model_calls,
                    verifications=verifications,
                    tool_steps=run_state.tool_steps,
                    usage=usage,
                )
                if decision.status == "complete":
                    final_text = decision.final_text.strip() or assistant_content
                    return await stop.finish_run(agent, run_state, final_text, run_state.tool_steps, usage)
                if decision.status == "continue":
                    verify_continuations += 1
                    if verify_continuations > agent.run_config.max_verify_continuations:
                        blocked = VerificationDecision(
                            status="blocked",
                            reason=f"Verifier requested continuation more than {agent.run_config.max_verify_continuations} times.",
                            final_text="Paused because the model repeatedly tried to stop before the task was complete.",
                            next_action=decision.next_action,
                        )
                        return await stop.pause_run(
                            agent, run_state, blocked, StopReason.BLOCKED, run_state.tool_steps, usage
                        )
                    agent.session.append_message(
                        {
                            "role": "system",
                            "content": agent.run_verifier.continuation_message(decision),
                            "metadata": {"synthetic": True, "source": "verification", "status": decision.status},
                        }
                    )
                    has_verifier_continuation = True
                    await agent._emit_event(
                        "run_continued",
                        run_state,
                        {
                            "reason": decision.reason,
                            "next_action": decision.next_action,
                            "model_calls": model_calls,
                            "verifications": verifications,
                            "tool_steps": run_state.tool_steps,
                            "usage": usage.to_dict(),
                        },
                    )
                    continue
                stop_reason = StopReason.NEEDS_INPUT if decision.status == "needs_input" else StopReason.BLOCKED
                return await stop.pause_run(agent, run_state, decision, stop_reason, run_state.tool_steps, usage)

            tool_budget_decision: BudgetDecision | None = None
            if agent._active_budget_ledger is not None:
                tool_budget_decision = agent._active_budget_ledger.check(
                    next_tool_steps=len(provider_event.tool_calls or [])
                )
            if tool_budget_decision is not None and not tool_budget_decision.allowed:
                await agent._cancel_tool_batch_for_budget(
                    run_state, provider_event.tool_calls or [], reason=tool_budget_decision.reason
                )
                paused = VerificationDecision(
                    status="continue",
                    reason=tool_budget_decision.reason,
                    final_text="",
                    next_action="Resume with a smaller next step, or increase the tool-step budget.",
                )
                stop_reason = stop.stop_reason_for_budget(tool_budget_decision)
                return await stop.pause_run(agent, run_state, paused, stop_reason, run_state.tool_steps, usage)

            forced_result = await tool_batch.execute(
                agent,
                run_state,
                provider_event.tool_calls or [],
                usage,
                tool_state,
                forced_agent_tool_call_id=forced_agent_tool_call_id,
            )
            if forced_result is not None:
                return forced_result

            agent._raise_if_cancelled()
            verify_continuations = 0
            stop_guard_continuations = 0
    except asyncio.CancelledError:
        agent._cancel_requested = True
        run_state.status = RunStatus.CANCELLED
        run_state.stop_reason = StopReason.CANCELLED
        if agent._active_stream_content:
            agent.session.append_message(
                {
                    "role": "assistant",
                    "content": agent._active_stream_content,
                    "metadata": {"partial": True, "stop_reason": StopReason.CANCELLED.value},
                },
                force_fsync=True,
            )
            agent._active_stream_content = ""
        await agent._emit_event(
            "run_cancelled",
            run_state,
            {
                "model_calls": model_calls,
                "verifications": verifications,
                "tool_steps": run_state.tool_steps,
                "stop_reason": StopReason.CANCELLED.value,
                "usage": usage.to_dict(),
            },
        )
        agent.session.writer.flush()
        raise
    except Exception as exc:
        if isinstance(exc, ProviderDeadlineExceeded):
            paused = VerificationDecision(
                status="continue",
                reason="Provider retry exceeded the current run deadline.",
                final_text="Paused because the provider retry deadline was reached. Progress has been saved.",
                next_action="Resume the session when the provider is available.",
            )
            return await stop.pause_run(
                agent, run_state, paused, StopReason.PAUSED_TIME_BUDGET, run_state.tool_steps, usage
            )
        if isinstance(exc, ProviderRetryExhausted):
            attempts = max(1, agent._active_provider_attempts or getattr(exc, "attempts", 1))
            usage.provider_attempts = (usage.provider_attempts or 0) + attempts
            usage.retry_attempts = (usage.retry_attempts or 0) + max(0, attempts - 1)
            usage.wall_time_ms = (usage.wall_time_ms or 0) + max(0, agent._active_provider_duration_ms)
            if agent._active_budget_ledger is not None:
                agent._active_budget_ledger.record_provider_usage(
                    None,
                    model_turn=True,
                    attempts=attempts,
                    retries=max(0, attempts - 1),
                    duration_ms=agent._active_provider_duration_ms,
                )
            paused = VerificationDecision(
                status="continue",
                reason="Provider retries were exhausted before a complete response arrived.",
                final_text="The model provider was temporarily unavailable after several retries. Progress has been saved.",
                next_action="Resume the session when the provider is healthy.",
            )
            return await stop.pause_run(
                agent, run_state, paused, StopReason.PROVIDER_RETRY_EXHAUSTED, run_state.tool_steps, usage
            )
        if context_control.is_context_overflow(exc):
            paused = VerificationDecision(
                status="continue",
                reason="Context recovery exhausted after an overflow response.",
                final_text="Paused because the provider still rejected the compacted context.",
                next_action="Resume with a narrower task or run /compact before continuing.",
            )
            return await stop.pause_run(
                agent, run_state, paused, StopReason.PAUSED_MODEL_BUDGET, run_state.tool_steps, usage
            )
        run_state.status = RunStatus.FAILED
        run_state.stop_reason = StopReason.ERROR
        await agent._emit_event(
            "run_failed",
            run_state,
            {
                "error": str(exc),
                "model_calls": model_calls,
                "verifications": verifications,
                "tool_steps": run_state.tool_steps,
                "stop_reason": StopReason.ERROR.value,
                "usage": usage.to_dict(),
            },
        )
        agent.session.writer.flush()
        return AgentRunResult(
            str(exc),
            run_state.tool_steps,
            model_calls,
            verifications,
            StopReason.ERROR,
            usage,
            turn_id=agent._active_turn_id,
            run_ids=(run_state.run_id,),
            continuation_count=agent._active_budget_continuations,
        )
    finally:
        if checkpoint_id:
            agent.session.finalize_checkpoint(checkpoint_id)

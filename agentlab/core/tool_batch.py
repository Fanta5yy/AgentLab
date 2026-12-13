"""Plan, approve, execute and record one batch of model tool calls."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from agentlab.core import context_control, stop, tool_feedback
from agentlab.core.models import AgentRunResult, ApprovalAction, ApprovalDecision, RunState, ToolStepState, UsageInfo
from agentlab.core.tool_executor import PlannedToolCall
from agentlab.core.tool_failures import RepeatedToolFailureGuard
from agentlab.providers.base import ToolCall
from agentlab.security.auto_reviewer import AutoReviewAction
from agentlab.security.models import (
    PermissionDecision,
    PermissionMode,
    effective_permission_policy,
    permission_context_from_run_config,
)
from agentlab.shell.errors import SHELL_UNAVAILABLE_CODE
from agentlab.tools import ToolRegistry, ToolResult, ToolStatus

if TYPE_CHECKING:
    from agentlab.core.agent import CodingAgent


def _bash_dedicated_file_tool_hint(command: str) -> str:
    """Telemetry-only hint; Bash remains executable and is never rejected."""
    import re

    text = command.strip()
    if re.search(r"(?:^|[;&|])\s*(?:cat|head|tail)\s+", text):
        return "Read"
    if re.search(r"(?:^|[;&|])\s*(?:grep|rg)\s+", text):
        return "Grep"
    if re.search(r"(?:^|[;&|])\s*find\s+", text):
        return "Glob"
    return ""


def _contains_mutable_tool(registry: ToolRegistry, planned: list[PlannedToolCall]) -> bool:
    """Whether an already-approved segment must finish before a new preview."""

    for item in planned:
        tool = registry.get(item.tool_call.name)
        if tool is None or not tool.tool_annotations.read_only:
            return True
    return False


def _merge_web_summary_usage(usage: UsageInfo, result: ToolResult) -> None:
    raw = result.metadata.get("web_summary_usage")
    if not isinstance(raw, dict):
        return
    usage.merge(
        UsageInfo(
            input_tokens=int(raw.get("input_tokens") or 0),
            output_tokens=int(raw.get("output_tokens") or 0),
            cost_usd=float(raw.get("cost_usd") or 0.0),
        )
    )


@dataclass(slots=True)
class ToolBatchState:
    """Guards live across model replies but never cross run boundaries."""

    shell_workspace_unavailable: bool = False
    shell_denied_counts: dict[str, int] = field(default_factory=dict)
    auto_review_denied_counts: dict[str, int] = field(default_factory=dict)
    research_error_counts: dict[str, int] = field(default_factory=dict)
    repeated_tool_failures: RepeatedToolFailureGuard = field(default_factory=RepeatedToolFailureGuard)


async def execute(
    agent: CodingAgent,
    run_state: RunState,
    tool_calls: list[ToolCall],
    usage: UsageInfo,
    state: ToolBatchState,
    *,
    forced_agent_tool_call_id: str,
) -> AgentRunResult | None:
    """Execute approved segments, then publish results in request order."""
    run_id = run_state.run_id
    planned_steps: list[tuple[ToolCall, dict, object, PermissionDecision]] = []
    planned_calls: list[PlannedToolCall] = []
    outcomes: list[tuple[ToolStepState, ToolResult]] = []
    started_tool_calls: set[str] = set()

    async def execute_segment(segment: list[PlannedToolCall]) -> None:
        for planned in segment:
            if planned.result is not None:
                continue
            started_tool_calls.add(planned.tool_call.id)
            await agent._emit_event(
                "tool_step_started",
                run_state,
                {
                    "tool_step_id": planned.step.tool_call_id,
                    "tool_call_id": planned.tool_call.id,
                    "name": planned.tool_call.name,
                    "model_call": run_state.model_calls,
                },
            )
        outcomes.extend(await agent.executor.execute_many(segment))

    for tool_index, tool_call in enumerate(tool_calls):
        agent._raise_if_cancelled()
        if tool_call.name == "Bash":
            command_text = str(tool_call.arguments.get("command") or "")
            dedicated = _bash_dedicated_file_tool_hint(command_text)
            if dedicated:
                await agent._emit_event(
                    "tool_selection",
                    run_state,
                    {
                        "tool_call_id": tool_call.id,
                        "name": "Bash",
                        "recommended_tool": dedicated,
                        "command": command_text,
                        "reason": "dedicated file tool can express this operation",
                    },
                )
        # Write tools are serial. Flush an earlier mutable segment
        # before preparing the next mutation against the workspace.
        if _contains_mutable_tool(agent.registry, planned_calls):
            await execute_segment(planned_calls)
            planned_calls.clear()
        step, decision, outcome = agent.executor.plan(run_id, tool_call)
        prepared_mutation, preparation_error = agent.executor.prepare_file_mutation(tool_call, run_id=run_id)
        preview_payload = prepared_mutation.diff_review.to_payload() if prepared_mutation is not None else None
        loop_result = preparation_error or tool_feedback.shell_loop_breaker_result(
            agent,
            tool_call,
            shell_workspace_unavailable=state.shell_workspace_unavailable,
            shell_denied_counts=state.shell_denied_counts,
        )
        if loop_result is None:
            loop_result = tool_feedback.research_loop_breaker_result(
                tool_call, research_error_counts=state.research_error_counts
            )
        if loop_result is None and state.repeated_tool_failures.should_block(tool_call.name, tool_call.arguments):
            loop_result = tool_feedback.repeated_failure_loop_breaker_result(tool_call)
        if loop_result is not None:
            decision = PermissionDecision.DENY
            step.permission_decision = decision.value
            step.status = ToolStatus.DENIED.value
            step.error_type = str(loop_result.metadata.get("error_type") or "loop_breaker_denied")
        payload = {
            "tool_call_id": tool_call.id,
            "name": tool_call.name,
            "arguments": tool_call.arguments,
            "decision": decision.value,
            "diff_preview": preview_payload,
            "metadata": step.metadata,
            "model_call": run_state.model_calls,
            "tool_index": tool_index,
        }
        if prepared_mutation is not None:
            await agent._emit_event(
                "workspace_change_prepared",
                run_state,
                {
                    "tool_call_id": tool_call.id,
                    "name": tool_call.name,
                    "files_modified": prepared_mutation.files_modified,
                    "file_changes": prepared_mutation.file_changes(),
                    "diff_review": preview_payload,
                },
            )
        await agent._emit_event("tool_requested", run_state, payload)
        if loop_result is not None:
            planned_calls.append(
                PlannedToolCall(
                    step=step,
                    tool_call=tool_call,
                    decision=decision,
                    outcome=outcome,
                    result=loop_result,
                    prepared_mutation=prepared_mutation,
                )
            )
            planned_steps.append((tool_call, payload, step, decision))
            continue
        if decision == PermissionDecision.ASK:
            explicit_ask_rule = outcome.metadata.get("matched_rule_action") == "ask"
            permission_policy = effective_permission_policy(
                permission_context_from_run_config(agent.run_config, mode=agent.permission_mode)
            )
            if permission_policy.auto_review_enabled and not explicit_ask_rule:
                review, classifier_audit = await agent.executor.auto_review(tool_call, outcome)
                if classifier_audit is not None:
                    step.metadata.update(
                        {
                            "auto_classifier_action": classifier_audit.action.value,
                            "auto_classifier_reason": classifier_audit.reason,
                            "auto_classifier_model": classifier_audit.model,
                            "auto_classifier_duration_ms": classifier_audit.duration_ms,
                            "auto_classifier_fallback": classifier_audit.fallback,
                            "auto_classifier_risk": classifier_audit.risk.value,
                            "auto_classifier_grant": classifier_audit.grant,
                        }
                    )
                if review.action == AutoReviewAction.APPROVE:
                    agent.executor.remember_approval(tool_call, ApprovalDecision.approve(), source="auto_reviewer")
                    agent.executor.record_auto_review(tool_call, review, classifier_audit)
                    decision = PermissionDecision.ALLOW
                    step.permission_decision = decision.value
                    step.metadata.update(
                        {"auto_review_action": review.action.value, "auto_review_reason": review.reason}
                    )
                    payload["decision"] = decision.value
                    payload["metadata"] = step.metadata
                    planned_steps.append((tool_call, payload, step, decision))
                    planned_calls.append(
                        PlannedToolCall(
                            step=step,
                            tool_call=tool_call,
                            decision=decision,
                            outcome=outcome,
                            prepared_mutation=prepared_mutation,
                        )
                    )
                    continue
                agent.executor.record_auto_review(tool_call, review, classifier_audit)
                if review.action == AutoReviewAction.REJECT_WITH_GUIDANCE:
                    denial_key = f"{tool_call.name}:{outcome.reason}"
                    state.auto_review_denied_counts[denial_key] = state.auto_review_denied_counts.get(denial_key, 0) + 1
                    if state.auto_review_denied_counts[denial_key] >= agent.run_config.auto_review_denial_limit:
                        step.metadata.update(
                            {
                                "auto_review_action": AutoReviewAction.ESCALATE_TO_USER.value,
                                "auto_review_reason": "repeated auto-review denial requires user intervention",
                                "auto_review_denial_count": state.auto_review_denied_counts[denial_key],
                            }
                        )
                        payload["metadata"] = step.metadata
                    else:
                        step.status = ToolStatus.DENIED.value
                        step.error_type = "auto_review_guidance"
                        step.metadata.update(
                            {
                                "auto_review_action": review.action.value,
                                "auto_review_reason": review.reason,
                                "auto_review_denial_count": state.auto_review_denied_counts[denial_key],
                            }
                        )
                        payload["metadata"] = step.metadata
                        guidance = tool_feedback.permission_guidance_result(
                            tool_call, outcome, review.reason, review.safer_alternative
                        )
                        planned_calls.append(
                            PlannedToolCall(
                                step=step,
                                tool_call=tool_call,
                                decision=PermissionDecision.DENY,
                                outcome=outcome,
                                result=guidance,
                                prepared_mutation=prepared_mutation,
                            )
                        )
                        planned_steps.append((tool_call, payload, step, PermissionDecision.DENY))
                        continue
                else:
                    step.metadata.update(
                        {"auto_review_action": review.action.value, "auto_review_reason": review.reason}
                    )
                payload["metadata"] = step.metadata
            await agent._emit_event("permission_requested", run_state, payload)
            approval_call = ToolCall(
                id=tool_call.id,
                name=tool_call.name,
                arguments={**tool_call.arguments, "_agentlab_permission": dict(step.metadata)},
            )
            approval = await agent.approve(approval_call, decision)
            if isinstance(approval, bool):
                approval = ApprovalDecision.approve() if approval else ApprovalDecision.deny()
            agent.executor.remember_approval(tool_call, approval)
            if approval.action == ApprovalAction.GUIDANCE:
                step.status = ToolStatus.DENIED.value
                step.error_type = "needs_user_guidance"
                guidance = tool_feedback.user_guidance_result(tool_call, approval.feedback, outcome)
                planned_calls.append(
                    PlannedToolCall(
                        step=step,
                        tool_call=tool_call,
                        decision=PermissionDecision.DENY,
                        outcome=outcome,
                        result=guidance,
                        prepared_mutation=prepared_mutation,
                    )
                )
                planned_steps.append((tool_call, payload, step, PermissionDecision.DENY))
                continue
            if not approval.approved:
                step.status = ToolStatus.DENIED.value
                step.error_type = "user_denied"
                denied = ToolResult(
                    ToolStatus.DENIED,
                    f"User denied tool: {tool_call.name}",
                    {"error_type": "user_denied", **outcome.metadata_dict()},
                )
                if tool_call.name == "Bash":
                    command_key = tool_feedback.shell_command_family(agent, tool_call)
                    state.shell_denied_counts[command_key] = state.shell_denied_counts.get(command_key, 0) + 1
                planned = PlannedToolCall(
                    step=step,
                    tool_call=tool_call,
                    decision=PermissionDecision.DENY,
                    outcome=outcome,
                    result=denied,
                    prepared_mutation=prepared_mutation,
                )
                planned_calls.append(planned)
                planned_steps.append((tool_call, payload, step, PermissionDecision.DENY))
                continue
            decision = PermissionDecision.ALLOW
            step.permission_decision = decision.value
        elif decision == PermissionDecision.DENY:
            step.status = ToolStatus.DENIED.value
            step.error_type = str(outcome.action.value)
            denied = tool_feedback.permission_denied_result(tool_call, outcome)
            planned_calls.append(
                PlannedToolCall(
                    step=step,
                    tool_call=tool_call,
                    decision=decision,
                    outcome=outcome,
                    result=denied,
                    prepared_mutation=prepared_mutation,
                )
            )
            planned_steps.append((tool_call, payload, step, decision))
            continue
        planned_steps.append((tool_call, payload, step, decision))
        planned_calls.append(
            PlannedToolCall(
                step=step, tool_call=tool_call, decision=decision, outcome=outcome, prepared_mutation=prepared_mutation
            )
        )

    await execute_segment(planned_calls)

    by_id = {step.tool_call_id: (step, result) for step, result in outcomes}
    for tool_call, payload, _, _ in planned_steps:
        matching = by_id.get(tool_call.id)
        if matching is None:
            continue
        step, result = matching
        _merge_web_summary_usage(usage, result)
        state.repeated_tool_failures.record(
            tool_call.name,
            tool_call.arguments,
            failed=tool_feedback.is_deterministic_tool_failure(result),
        )
        actually_started = tool_call.id in started_tool_calls
        if actually_started:
            run_state.tool_steps += 1
        if actually_started and agent._active_budget_ledger is not None:
            tool_decision = agent._active_budget_ledger.record_tool_step(
                progress=result.status == ToolStatus.OK,
                duration_ms=step.duration_ms or 0,
            )
            if not tool_decision.allowed:
                # The current result is durable and is still fed
                # back to the model; the next loop boundary will
                # turn this decision into a deterministic pause.
                await agent._emit_event(
                    "budget_threshold_reached",
                    run_state,
                    {
                        "kind": tool_decision.kind,
                        "metric": tool_decision.metric,
                        "reason": tool_decision.reason,
                        "used": tool_decision.used,
                        "limit": tool_decision.limit,
                    },
                )
        if result.status not in {ToolStatus.DENIED, ToolStatus.CANCELLED}:
            await agent._emit_event("tool_started", run_state, payload)

        finished_payload = {
            **payload,
            "result": result.content,
            "status": result.status.value,
            "metadata": result.metadata,
            "duration_ms": step.duration_ms,
            "error_type": step.error_type,
        }
        await agent._emit_event("tool_finished", run_state, finished_payload)
        if actually_started:
            await agent._emit_event(
                "tool_step_finished",
                run_state,
                {
                    "tool_step_id": step.tool_call_id,
                    "tool_call_id": tool_call.id,
                    "name": tool_call.name,
                    "status": result.status.value,
                    "progress": result.status == ToolStatus.OK,
                    "duration_ms": step.duration_ms,
                    "error_type": step.error_type,
                },
            )
        if result.metadata.get("transaction_id"):
            change_event = (
                "workspace_change_committed"
                if result.status in {ToolStatus.OK, ToolStatus.ERROR}
                else "workspace_change_failed"
            )
            await agent._emit_event(
                change_event,
                run_state,
                {
                    "tool_call_id": tool_call.id,
                    "name": tool_call.name,
                    "transaction_id": result.metadata.get("transaction_id"),
                    "files_modified": result.metadata.get("files_modified", []),
                    "file_changes": result.metadata.get("file_changes", []),
                    "diff_review": result.metadata.get("diff_review", {}),
                    "error": result.content if result.status != ToolStatus.OK else "",
                },
            )
        elif result.metadata.get("error_type") in {
            "file_not_read",
            "partial_read",
            "stale_file",
            "checkpoint_incomplete",
            "transaction_conflict",
        }:
            await agent._emit_event(
                "workspace_change_failed",
                run_state,
                {
                    "tool_call_id": tool_call.id,
                    "name": tool_call.name,
                    "error": result.content,
                    "error_type": result.metadata.get("error_type"),
                },
            )
        await agent._emit_task_event_if_needed(run_state, result)
        if agent._is_approved_plan_result(result):
            agent.set_permission_mode(PermissionMode.normalize(result.metadata.get("next_permission_mode")))
        await agent._emit_plan_event_if_needed(run_state, result, run_state.user_text)
        if str(result.metadata.get("event") or "") == "plan_entered":
            agent.set_permission_mode(PermissionMode.PLAN)
            agent.run_config.plan_write_path = str(result.metadata.get("planPath") or "")
        if result.status == ToolStatus.OK:
            agent._active_progress_evidence.append(tool_feedback.tool_progress_evidence(tool_call.name, result))
        if tool_call.name == "Bash" and result.metadata.get("error_code") == SHELL_UNAVAILABLE_CODE:
            state.shell_workspace_unavailable = True
        tool_feedback.record_research_tool_error(tool_call, result, state.research_error_counts)
        tool_feedback.record_web_evidence_result(agent, tool_call, result)
        agent.session.append_message(
            {
                "role": "tool",
                "tool_call_id": tool_call.id,
                "name": tool_call.name,
                "content": result.to_model_content(),
                "metadata": result.metadata,
            }
        )
        if tool_call.id == forced_agent_tool_call_id:
            return await stop.finish_run(agent, run_state, result.content, run_state.tool_steps, usage)
        if agent._is_approved_plan_result(result):
            agent._append_approved_plan_execution_message(result)

        if (
            not agent._cancel_requested
            and agent.run_config.auto_compact_enabled
            and context_control.request_context_status(agent, agent.context.build_messages()).needs_compaction
            and agent.context.has_compactable_messages()
        ):
            compacted = await context_control.compact_context(
                agent,
                focus="",
                initiation="auto",
                cause="proactive",
                phase="post_tool",
            )
            agent._merge_last_compaction_usage(usage)
            await context_control.record_compaction(agent, run_id, run_state, compacted)
            usage.merge(context_control.request_context_status(agent, agent.context.build_messages()).usage())

    return None

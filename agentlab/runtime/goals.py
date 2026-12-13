"""在同一用户轮次的预算内判断并继续活动目标。"""

from __future__ import annotations

import os

from agentlab.core.agent import CodingAgent
from agentlab.core.budget import RunUsageLedger
from agentlab.core.goal import GoalEvaluator, GoalStatus, GoalVerdict
from agentlab.core.models import AgentRunResult, StopReason
from agentlab.core.stop import stop_reason_for_budget
from agentlab.core.verification import VerificationDecision


async def continue_active_goal(
    agent: CodingAgent,
    result: AgentRunResult,
    *,
    budget_ledger: RunUsageLedger | None = None,
) -> AgentRunResult:
    """Evaluate a goal only after a normal turn and continue when needed."""
    goal = agent.session.current_goal()
    if goal is None or not goal.active or agent.agent_supervisor.active_ids():
        return result
    if result.stop_reason == StopReason.ERROR:
        agent.session.clear_goal(error=True, reason="unrecoverable agent/provider error")
        return result
    if result.stop_reason != StopReason.SUCCESS:
        # A paused/cancelled run leaves the Goal active for a later user
        # turn; it must not consume automatic continuation quota while
        # the provider or budget is unavailable.
        return result
    evaluator = GoalEvaluator(agent.provider, model=agent.model)
    continuations = 0
    max_continuations = max(
        0, int(getattr(agent.run_config, "max_goal_continuations_per_turn", agent.run_config.max_goal_continuations))
    )
    turn_id = result.turn_id or f"turn-{os.urandom(6).hex()}"
    ledger = budget_ledger or RunUsageLedger(
        policy=agent.run_config.budget_policy, backstop=agent.run_config.backstop_policy
    )
    while goal.active:
        evaluation_run_id = result.run_ids[-1] if result.run_ids else f"goal-{os.urandom(6).hex()}"

        async def record_attempt(attempt) -> None:
            agent.session.append_run_ledger_event(
                "provider_attempt_started" if attempt.status == "started" else "provider_attempt_finished",
                {
                    "turn_id": turn_id,
                    "run_id": evaluation_run_id,
                    "component": "goal_evaluator",
                    "attempt": attempt.attempt,
                    "retry": attempt.retry,
                    "status": attempt.status,
                    "duration_ms": attempt.duration_ms,
                    "error_type": attempt.error_type,
                    "retry_after_seconds": attempt.retry_after_seconds,
                },
                force_fsync=attempt.status != "started",
            )

        try:
            verdict, reason, tokens = await evaluator.evaluate(
                goal.condition,
                agent.session.messages(),
                attempt_callback=record_attempt,
            )
        except Exception as exc:
            agent.session.append(
                "goal_evaluation",
                {"goal_id": goal.goal_id, "verdict": "not_yet", "reason": f"evaluator unavailable: {exc}"},
                force_fsync=True,
            )
            return result
        evaluator_usage = getattr(evaluator, "last_usage", None)
        if evaluator_usage is None and tokens:
            from agentlab.core.models import UsageInfo

            evaluator_usage = UsageInfo(input_tokens=tokens, usage_known=True)
        evaluator_attempts = max(1, int(getattr(evaluator, "last_attempts", 0) or 1))
        evaluator_duration_ms = max(0, int(getattr(evaluator, "last_duration_ms", 0) or 0))
        result.usage.merge(evaluator_usage)
        result.usage.provider_attempts = (result.usage.provider_attempts or 0) + evaluator_attempts
        result.usage.retry_attempts = (result.usage.retry_attempts or 0) + max(0, evaluator_attempts - 1)
        result.usage.wall_time_ms = (result.usage.wall_time_ms or 0) + evaluator_duration_ms
        evaluator_decision = ledger.record_provider_usage(
            evaluator_usage,
            auxiliary=True,
            attempts=evaluator_attempts,
            retries=max(0, evaluator_attempts - 1),
            duration_ms=evaluator_duration_ms,
        )
        goal.evaluated_turns += 1
        goal.token_spend += tokens
        goal.last_verdict = verdict
        goal.last_reason = reason
        from agentlab.storage import now_iso

        goal.last_evaluated_at = now_iso()
        if verdict == GoalVerdict.MET:
            goal.status = GoalStatus.ACHIEVED
        elif verdict == GoalVerdict.IMPOSSIBLE:
            goal.status = GoalStatus.IMPOSSIBLE
        agent.session.record_goal_evaluation(
            goal,
            verdict,
            reason,
            usage=evaluator_usage.to_dict() if evaluator_usage else None,
            turn_id=turn_id,
            run_id=evaluation_run_id,
            goal_evaluation_id=f"goal-eval-{os.urandom(6).hex()}",
        )
        if not evaluator_decision.allowed:
            result.stop_reason = stop_reason_for_budget(evaluator_decision)
            result.final_text = agent.run_verifier.pause_message(
                VerificationDecision(
                    status="continue",
                    reason=evaluator_decision.reason,
                    next_action="Resume the session to continue the active Goal.",
                ),
                reason=result.stop_reason.value,
            )
            return result
        if verdict != GoalVerdict.NOT_YET:
            return result
        if continuations >= max_continuations:
            return result
        decision = ledger.check(next_model_turns=1)
        if not decision.allowed:
            result.stop_reason = stop_reason_for_budget(decision)
            result.final_text = agent.run_verifier.pause_message(
                VerificationDecision(
                    status="continue",
                    reason=decision.reason,
                    next_action="Resume the session to continue the active Goal.",
                ),
                reason=result.stop_reason.value,
            )
            return result
        continuations += 1
        directive = (
            "Continue working toward the active Goal using only durable progress and transcript evidence.\n"
            f"Goal: {goal.condition}\nEvaluator reason: {reason}"
        )
        agent.session.append_message(
            {"role": "system", "content": directive, "metadata": {"synthetic": True, "source": "goal_continuation"}},
            force_fsync=True,
        )
        agent.session.append_run_ledger_event(
            "run_auto_continued",
            {
                "turn_id": turn_id,
                "parent_run_id": result.run_ids[-1] if result.run_ids else "",
                "continuation_index": continuations,
                "reason": reason,
            },
            force_fsync=True,
        )
        child = await agent.run(
            directive,
            display_text="Goal continuation",
            message_metadata={
                "synthetic": True,
                "source": "goal_continuation",
                "turn_id": turn_id,
                "parent_run_id": result.run_ids[-1] if result.run_ids else "",
                "continuation_index": continuations,
            },
            budget_ledger=ledger,
        )
        result = _merge_turn_results(result, child, continuation_count=continuations)
        if child.stop_reason != StopReason.SUCCESS:
            return result
        if agent.agent_supervisor.active_ids():
            return result
        goal = agent.session.current_goal()
        if goal is None:
            return result
    return result


def _merge_turn_results(
    previous: AgentRunResult, current: AgentRunResult, *, continuation_count: int
) -> AgentRunResult:
    previous.final_text = current.final_text
    previous.tool_steps += current.tool_steps
    previous.model_calls += current.model_calls
    previous.verifications += current.verifications
    previous.usage.merge(current.usage)
    previous.stop_reason = current.stop_reason
    previous.turn_id = previous.turn_id or current.turn_id
    previous.run_ids = tuple(dict.fromkeys((*previous.run_ids, *current.run_ids)))
    previous.continuation_count = max(previous.continuation_count, continuation_count, current.continuation_count)
    return previous

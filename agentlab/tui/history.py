"""将子代理历史归约为面板使用的只读视图。"""

from agentlab.session.history import SubagentHistory
from agentlab.session.models import SessionEvent
from agentlab.tui.adapters import adapt_session_event
from agentlab.tui.events import reduce_event
from agentlab.tui.state import AgentViewState, AppState, SubagentDetail, TranscriptEntry, TranscriptKind


def project_history(history: SubagentHistory | None) -> SubagentDetail | None:
    if history is None:
        return None
    agent_id = history.record.agent_id
    agent = AgentViewState.from_payload(history.record.to_dict())
    detail = SubagentDetail(agent=agent, error=history.error, result=history.result)
    state = AppState()
    user_messages = model_call = 0
    try:
        for index, entry in enumerate(history.events):
            payload = dict(entry.payload)
            if entry.type == "message":
                metadata = dict(payload.get("metadata") or {})
                if payload.get("role") == "user":
                    user_messages += 1
                    if user_messages > 1:
                        entry = state.transcript.upsert(
                            TranscriptEntry(
                                id=f"{agent_id}:user:{user_messages - 1}",
                                kind=TranscriptKind.USER,
                                run_id=agent_id,
                                title="You",
                                content=str(payload.get("content") or ""),
                                status="ok",
                            )
                        )
                        entry.touch()
                        continue
                metadata["run_id"] = agent_id
                if payload.get("role") == "assistant":
                    model_call += 1
                metadata["model_call"] = model_call
                payload["metadata"] = metadata
            event = SessionEvent(str(entry.type or ""), payload, entry.created_at)
            adapted = adapt_session_event(event, fallback_index=index)
            if adapted is not None:
                reduce_event(state, adapted)

        if history.result:
            loaded = history.result
            usage = dict(loaded.get("usage") or {})
            detail.agent.input_tokens = max(
                detail.agent.input_tokens, int(usage.get("input_tokens") or 0)
            )
            detail.agent.output_tokens = max(
                detail.agent.output_tokens, int(usage.get("output_tokens") or 0)
            )
            detail.agent.duration_ms = max(
                detail.agent.duration_ms, int(loaded.get("duration_ms") or 0)
            )
            detail.agent.result = detail.agent.result or str(
                loaded.get("headline") or loaded.get("summary") or ""
            )
            status = str(loaded.get("status") or "")
            detail.agent.outcome = status or detail.agent.outcome
            detail.agent.termination_reason = str(loaded.get("termination_reason") or detail.agent.termination_reason)
            if status == "blocked":
                detail.agent.phase = "blocked"
            elif status == "error":
                detail.agent.phase = "failed"
            elif status == "paused":
                detail.agent.phase = "paused"
            elif status in {"ok", "partial"}:
                detail.agent.phase = "completed"

    except (ValueError, TypeError):
        detail.error = history.error or "Subagent result is unavailable."
    detail.transcript = state.transcript
    return detail

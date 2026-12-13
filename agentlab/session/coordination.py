"""从会话事件恢复目标与团队状态。"""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from agentlab.core.goal import GoalState, GoalStatus, GoalVerdict
from agentlab.session.models import SessionEvent
from agentlab.session.state import RuntimeStateSnapshot, TeamMailboxMessage, TeamState
from agentlab.storage import now_iso

if TYPE_CHECKING:
    from agentlab.session.session import SessionRuntime


def current_goal(session: SessionRuntime) -> GoalState | None:
    """Rebuild the current goal solely from durable goal events."""
    state: GoalState | None = None
    for entry in session.reader.active_entries(repair=True):
        payload = entry.payload
        if entry.type == "goal_set":
            try:
                state = GoalState.from_dict(payload.get("goal") if isinstance(payload.get("goal"), dict) else payload)
            except (TypeError, ValueError):
                continue
        elif state is not None and str(payload.get("goal_id") or "") == state.goal_id:
            if entry.type == "goal_evaluation":
                state.evaluated_turns = int(payload.get("evaluated_turns") or state.evaluated_turns)
                state.token_spend = int(payload.get("token_spend") or state.token_spend)
                state.last_verdict = GoalVerdict(
                    str(payload.get("verdict") or state.last_verdict or GoalVerdict.NOT_YET)
                )
                state.last_reason = str(payload.get("reason") or "")
                state.last_evaluated_at = str(payload.get("evaluated_at") or entry.timestamp)
            elif entry.type in {"goal_achieved", "goal_impossible", "goal_cleared"}:
                state.status = GoalStatus(
                    str(
                        payload.get("status")
                        or {
                            "goal_achieved": GoalStatus.ACHIEVED.value,
                            "goal_impossible": GoalStatus.IMPOSSIBLE.value,
                            "goal_cleared": GoalStatus.CLEARED.value,
                        }[entry.type]
                    )
                )
                state.last_reason = str(payload.get("reason") or state.last_reason)
            elif entry.type == "goal_checkin":
                state.idle_checkins_since_prompt = int(
                    payload.get("idle_checkins_since_prompt") or state.idle_checkins_since_prompt
                )
                state.checkin_interval_minutes = int(
                    payload.get("checkin_interval_minutes") or state.checkin_interval_minutes
                )
    return state


def set_goal(session: SessionRuntime, condition: str) -> GoalState:
    from agentlab.core.goal import GoalController

    state = GoalController().set(condition)
    session.append("goal_set", {"goal_id": state.goal_id, "goal": state.to_dict()}, force_fsync=True)
    return state


def clear_goal(session: SessionRuntime, *, error: bool = False, reason: str = "") -> GoalState | None:
    state = session.current_goal()
    if state is None:
        return None
    state.status = GoalStatus.ERROR_CLEARED if error else GoalStatus.CLEARED
    state.last_reason = reason
    session.append(
        "goal_cleared", {"goal_id": state.goal_id, "status": state.status.value, "reason": reason}, force_fsync=True
    )
    return state


def record_goal_evaluation(
    session: SessionRuntime,
    state: GoalState,
    verdict: GoalVerdict,
    reason: str = "",
    *,
    usage: dict[str, Any] | None = None,
    turn_id: str = "",
    run_id: str = "",
    goal_evaluation_id: str = "",
) -> SessionEvent:
    state.last_verdict = verdict
    state.last_reason = reason
    payload = {
        "goal_id": state.goal_id,
        "verdict": verdict.value,
        "reason": reason,
        "evaluated_turns": state.evaluated_turns,
        "token_spend": state.token_spend,
        "evaluated_at": state.last_evaluated_at or now_iso(),
        "usage": dict(usage or {}),
        "turn_id": turn_id,
        "run_id": run_id,
        "goal_evaluation_id": goal_evaluation_id,
    }
    session.append("goal_evaluation", payload, force_fsync=True)
    terminal = {GoalVerdict.MET: "goal_achieved", GoalVerdict.IMPOSSIBLE: "goal_impossible"}.get(verdict)
    if terminal:
        session.append(
            terminal, {"goal_id": state.goal_id, "status": state.status.value, "reason": reason}, force_fsync=True
        )
    return SessionEvent("goal_evaluation", payload, now_iso())


def record_goal_checkin(session: SessionRuntime, state: GoalState, reason: str = "background") -> SessionEvent:
    payload = {
        "goal_id": state.goal_id,
        "reason": reason,
        "idle_checkins_since_prompt": state.idle_checkins_since_prompt,
        "checkin_interval_minutes": state.checkin_interval_minutes,
    }
    return session.append("goal_checkin", payload, force_fsync=True)


def maybe_goal_checkin(
    session: SessionRuntime, elapsed_minutes: float, *, reason: str = "background"
) -> GoalState | None:
    state = session.current_goal()
    if (
        state is None
        or state.status != GoalStatus.ACTIVE
        or elapsed_minutes < state.checkin_interval_minutes
        or state.idle_checkins_since_prompt >= 3
    ):
        return None
    state.idle_checkins_since_prompt += 1
    state.checkin_interval_minutes *= 2
    session.record_goal_checkin(state, reason)
    return state


def runtime_state_snapshot(session: SessionRuntime) -> RuntimeStateSnapshot:
    plan = session.latest_plan()
    plan_payload = asdict(plan) if plan else None
    team = None
    for entry in reversed(session.reader.active_entries(repair=True)):
        if entry.type == "team_state":
            value = dict(entry.payload)
            team = TeamState(
                str(value.get("team_id") or ""),
                str(value.get("leader_agent_id") or ""),
                str(value.get("task_list_id") or session.task_list_id),
                bool(value.get("enabled")),
                [str(item) for item in value.get("member_ids", [])],
                dict(value.get("member_names") or {}),
                str(value.get("display_mode") or "single"),
                str(value.get("mailbox_root") or ""),
                str(value.get("team_status") or "active"),
            )
            break
    verifications = [entry for entry in session.reader.active_entries(repair=True) if entry.type == "verification"]
    handoffs = [
        entry.payload
        for entry in session.reader.active_entries(repair=True)
        if entry.type in {"agent_finished", "subagent_event"}
    ][-5:]
    return RuntimeStateSnapshot(
        plan_payload,
        session.tasks.list(),
        session.current_goal(),
        session.latest_agents(),
        team,
        dict(verifications[-1].payload) if verifications else {},
        handoffs,
    )


def current_team(session: SessionRuntime) -> TeamState | None:
    for entry in reversed(session.reader.active_entries(repair=True)):
        if entry.type != "team_state":
            continue
        value = dict(entry.payload)
        return TeamState(
            str(value.get("team_id") or ""),
            str(value.get("leader_agent_id") or ""),
            str(value.get("task_list_id") or session.task_list_id),
            bool(value.get("enabled")),
            [str(item) for item in value.get("member_ids", [])],
            dict(value.get("member_names") or {}),
            str(value.get("display_mode") or "single"),
            str(value.get("mailbox_root") or ""),
            str(value.get("team_status") or "active"),
        )
    return None


def enable_team(session: SessionRuntime, leader_agent_id: str) -> TeamState:
    """Create the single shared team boundary for this session."""
    leader_agent_id = leader_agent_id.strip()
    if not leader_agent_id:
        raise ValueError("Team leader agent id cannot be empty")
    current = session.current_team()
    if current is not None and current.enabled:
        raise ValueError("A session can have only one active team")
    team = TeamState(
        team_id=f"team-{uuid4().hex[:12]}",
        leader_agent_id=leader_agent_id,
        task_list_id=session.task_list_id,
        enabled=True,
        member_ids=[leader_agent_id],
        mailbox_root=str((session.session_dir / "mailbox").relative_to(session.session_dir)),
    )
    mailbox_path = session.session_dir / team.mailbox_root
    mailbox_path.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        mailbox_path.chmod(0o700)
    except OSError:
        pass
    session.append("team_state", team.to_dict(), force_fsync=True)
    return team


def update_team_members(session: SessionRuntime, team: TeamState, member_ids: list[str]) -> TeamState:
    members = [str(item).strip() for item in member_ids if str(item).strip()]
    team.member_ids = list(dict.fromkeys([team.leader_agent_id, *members]))
    known = {record.agent_id: record.agent_name for record in session.latest_agents()}
    team.member_names = {
        member_id: known.get(member_id, team.member_names.get(member_id, "")) for member_id in team.member_ids
    }
    session.append("team_state", team.to_dict(), force_fsync=True)
    return team


def send_team_message(session: SessionRuntime, payload: TeamMailboxMessage | dict[str, Any]) -> TeamMailboxMessage:
    """Validate and durably append one mailbox envelope."""
    if isinstance(payload, TeamMailboxMessage):
        message = payload
    else:
        value = dict(payload)
        value.setdefault("created_at", now_iso())
        message = TeamMailboxMessage.model_validate(value)
    team = session.current_team()
    if team is None or not team.enabled or message.team_id != team.team_id:
        raise ValueError("Team mailbox is not active for this session")
    members = set(team.member_ids)
    if message.sender_id not in members or message.recipient_id not in members:
        raise ValueError("Team mailbox sender and recipient must be team members")
    session.append("team_event", {"event": "mailbox_message", **message.to_dict()}, force_fsync=True)
    return message


def team_messages(session: SessionRuntime, recipient_id: str = "") -> list[TeamMailboxMessage]:
    result: list[TeamMailboxMessage] = []
    for entry in session.reader.active_entries(repair=True):
        if entry.type != "team_event" or entry.payload.get("event") != "mailbox_message":
            continue
        if recipient_id and str(entry.payload.get("recipient_id") or "") != recipient_id:
            continue
        try:
            payload = {key: value for key, value in entry.payload.items() if key != "event"}
            result.append(TeamMailboxMessage.model_validate(payload))
        except Exception:
            continue
    return result

"""Send, retrieve or stop work in the current session."""

from __future__ import annotations

import json
from typing import Any

from pydantic import AliasChoices, BaseModel, ConfigDict, Field

from agentlab.security.models import ToolCapability
from agentlab.tools.artifacts import _resolve_session_artifact
from agentlab.tools.base import ToolAnnotations, ToolExecutionContext, ToolResult, ToolStatus
from agentlab.tools.files.common import WorkspaceTool


class SendMessageArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    agent_id: str = Field(min_length=1, validation_alias=AliasChoices("agent_id", "agentId"))
    message: str = ""
    wait: bool = True
    timeout_seconds: int = Field(
        default=0, ge=0, le=600, validation_alias=AliasChoices("timeout_seconds", "timeoutSeconds")
    )


class TeamMessageArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    recipient_id: str = Field(min_length=1, validation_alias=AliasChoices("recipient_id", "recipientId"))
    message: str = Field(min_length=1, max_length=20_000)
    message_type: str = Field(
        default="message",
        validation_alias=AliasChoices("message_type", "messageType"),
        pattern="^(message|task_assignment|task_result|shutdown_request|plan_approval|idle_notification)$",
    )
    task_id: str = Field(default="", validation_alias=AliasChoices("task_id", "taskId"))


class TeamMessageTool(WorkspaceTool):
    name = "TeamMessage"
    description = "Send a validated message to a teammate in the current Agent Teams mailbox."
    args_model = TeamMessageArgs
    annotations = ToolAnnotations(
        read_only=False,
        side_effects=True,
        capabilities=(ToolCapability.SUBAGENT, ToolCapability.SESSION_MUTATION),
        session_mutation=True,
    )

    async def run(self, args: TeamMessageArgs, ctx: ToolExecutionContext) -> ToolResult:
        if ctx.session is None or not bool(getattr(ctx.run_config, "teams_enabled", False)):
            return ToolResult(
                ToolStatus.ERROR,
                "Agent Teams are disabled. Set AGENTLAB_ENABLE_TEAMS=1.",
                {"error_type": "teams_disabled"},
            )
        from agentlab.session.state import TeamMailboxMessage
        from agentlab.storage import now_iso

        team = ctx.session.current_team()
        if team is None:
            # Enabling the feature flag is the explicit opt-in boundary; the
            # first mailbox operation can lazily create the single in-process
            # team instead of requiring a hidden setup command.
            team = ctx.session.enable_team(ctx.run_id or "main")
            await ctx.emit_progress({"event": "team_state", **team.to_dict()})
        if not team.enabled:
            return ToolResult(ToolStatus.ERROR, "No active team in this session.", {"error_type": "team_not_found"})
        # Main-agent run ids are ephemeral UUIDs, while the Team roster uses
        # the stable leader agent id. Teammate runs use their stable
        # ``agent-...`` id directly.
        sender = str(ctx.run_id or "")
        if sender not in set(team.member_ids):
            sender = team.leader_agent_id
        try:
            envelope = TeamMailboxMessage(
                type=args.message_type,
                message=args.message,
                sender_id=sender,
                recipient_id=args.recipient_id,
                team_id=team.team_id,
                task_id=args.task_id,
                created_at=now_iso(),
            )
            sent = ctx.session.send_team_message(envelope)
        except Exception as exc:
            return ToolResult(ToolStatus.ERROR, str(exc), {"error_type": "team_message_invalid"})
        await ctx.emit_progress({"event": "team_event", **sent.to_dict()})
        return ToolResult(
            ToolStatus.OK,
            f"Message sent to teammate {args.recipient_id}.",
            {"team_id": team.team_id, "recipient_id": args.recipient_id, "message_type": args.message_type},
        )


class SendMessageTool(WorkspaceTool):
    name = "SendMessage"
    description = "Send direction to an active background subagent, wait for it to finish, or read its terminal result."
    prompt_guidance = (
        "Use wait=true only when a specific worker result is required to continue; do not poll subagent artifacts."
    )
    args_model = SendMessageArgs
    annotations = ToolAnnotations(
        read_only=False,
        side_effects=True,
        capabilities=(ToolCapability.SUBAGENT, ToolCapability.SESSION_MUTATION),
        session_mutation=True,
    )

    async def run(self, args: SendMessageArgs, ctx: ToolExecutionContext) -> ToolResult:
        session = ctx.session
        if session is None:
            return ToolResult(ToolStatus.ERROR, "SendMessage requires an active session.", {"error_type": "tool_error"})
        record = session.get_agent(args.agent_id)
        if record is None:
            return ToolResult(
                ToolStatus.ERROR,
                f"Subagent not found: {args.agent_id}",
                {"error_type": "agent_not_found", "agent_id": args.agent_id},
            )
        supervisor = ctx.agent_supervisor or ctx.subagent_supervisor
        if args.message.strip():
            send = getattr(supervisor, "send_message", None) if supervisor is not None else None
            accepted = await send(args.agent_id, args.message) if send is not None else False
            if not accepted:
                return ToolResult(
                    ToolStatus.ERROR,
                    f"Subagent is not running and cannot receive a new message: {args.agent_id}",
                    {"error_type": "agent_not_running", "agent_id": args.agent_id},
                )
            session.append(
                "agent_message",
                {
                    "agent_id": args.agent_id,
                    "message": args.message.strip(),
                    "direction": "to_agent",
                    "summary": args.message.strip()[:160],
                },
                force_fsync=True,
            )
        timeout = args.timeout_seconds or 0
        if args.wait and supervisor is not None:
            join = getattr(supervisor, "join", None)
            if join is not None:
                try:
                    await join(args.agent_id, timeout_seconds=timeout)
                except TimeoutError:
                    record = session.get_agent(args.agent_id) or record
                    return ToolResult(
                        ToolStatus.OK,
                        _agent_status_content(record),
                        {
                            "source": "agent",
                            "agent_id": args.agent_id,
                            "status": record.status.value,
                            "result_ref": record.result_ref,
                            "transcript_ref": record.transcript_ref,
                        },
                    )
        record = session.get_agent(args.agent_id) or record
        if record.status.value in {"completed", "blocked", "failed"} and record.result_ref:
            result_path = _resolve_session_artifact(session, record.result_ref, artifacts_only=True)
            if result_path is not None and result_path.exists():
                text = result_path.read_text(encoding="utf-8", errors="replace")
                metadata = {
                    "source": "agent",
                    "agent_id": args.agent_id,
                    "status": record.status.value,
                    "result_ref": record.result_ref,
                    "transcript_ref": record.transcript_ref,
                }
                try:
                    payload = json.loads(text)
                    metadata["result"] = payload
                    text = _agent_handoff_content(payload, record)
                except json.JSONDecodeError:
                    pass
                return ToolResult(ToolStatus.OK, text, metadata)
        return ToolResult(
            ToolStatus.OK,
            _agent_status_content(record),
            {
                "source": "agent",
                "agent_id": args.agent_id,
                "status": record.status.value,
                "result_ref": record.result_ref,
                "transcript_ref": record.transcript_ref,
            },
        )


class TaskStopArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    agent_id: str = Field(min_length=1, validation_alias=AliasChoices("agent_id", "agentId", "task_id", "taskId"))

    @property
    def task_id(self) -> str:
        return self.agent_id


# Terminal worker states where there is no run left to cancel.
_TASK_STOP_TERMINAL = frozenset({"completed", "failed", "cancelled", "dismissed", "interrupted", "blocked"})


class TaskStopTool(WorkspaceTool):
    name = "TaskStop"
    description = "Stop a running background subagent by its agent id (agent-xxxx) or task id, cancelling the run at the next safe boundary."
    prompt_guidance = "Use when a background subagent is no longer needed, has diverged, or is stuck. The worker keeps its transcript for review; only the run is cancelled."
    args_model = TaskStopArgs
    annotations = ToolAnnotations(
        read_only=False,
        side_effects=True,
        capabilities=(ToolCapability.SUBAGENT, ToolCapability.SESSION_MUTATION),
        session_mutation=True,
    )

    async def run(self, args: TaskStopArgs, ctx: ToolExecutionContext) -> ToolResult:
        session = ctx.session
        if session is None:
            return ToolResult(
                ToolStatus.ERROR,
                "TaskStop requires an active session.",
                {"error_type": "tool_error", "retryable": False},
            )
        record = session.get_agent(args.agent_id)
        if record is None:
            for candidate in session.latest_agents():
                if candidate.task_id and candidate.task_id == args.agent_id:
                    record = candidate
                    break
        if record is None:
            running = [
                candidate for candidate in session.latest_agents() if candidate.status.value not in _TASK_STOP_TERMINAL
            ]
            return ToolResult(
                ToolStatus.ERROR,
                f"No background subagent found for id: {args.agent_id}. Running subagents: {', '.join(c.agent_id for c in running[:8]) or 'none'}",
                {"error_type": "agent_not_found", "agent_id": args.agent_id, "running": [c.agent_id for c in running]},
            )
        if record.status.value in _TASK_STOP_TERMINAL:
            return ToolResult(
                ToolStatus.OK,
                f"Subagent {record.agent_id} is already {record.status.value}; nothing to stop.",
                {"source": "agent", "agent_id": record.agent_id, "status": record.status.value},
            )
        supervisor = ctx.agent_supervisor or ctx.subagent_supervisor
        stop = getattr(supervisor, "stop", None) if supervisor is not None else None
        stopped = await stop(record.agent_id) if stop is not None else False
        record = session.get_agent(record.agent_id) or record
        if not stopped:
            return ToolResult(
                ToolStatus.OK,
                f"Subagent {record.agent_id} is no longer running; nothing to stop.",
                {"source": "agent", "agent_id": record.agent_id, "status": record.status.value},
            )
        return ToolResult(
            ToolStatus.OK,
            f"Stopped background subagent {record.agent_id} [{record.status.value}] {record.agent_name}: {record.task}",
            {
                "source": "agent",
                "agent_id": record.agent_id,
                "status": record.status.value,
                "result_ref": record.result_ref,
                "transcript_ref": record.transcript_ref,
            },
        )


def _agent_status_content(record) -> str:
    lines = [
        f"Subagent {record.agent_id} [{record.status.value}] {record.agent_name}: {record.task}",
        f"Result: {record.result_ref or 'pending'}",
        f"Transcript: {record.transcript_ref or 'pending'}",
    ]
    if record.last_event:
        lines.append(f"Last: {record.last_event}")
    if record.waiting_for:
        lines.append(f"Waiting for: {record.waiting_for}")
    return "\n".join(lines)


def _agent_handoff_content(payload: dict[str, Any], record) -> str:
    lines = [
        f"Subagent {record.agent_id} [{payload.get('status') or record.status.value}] {record.agent_name}",
        str(payload.get("headline") or record.last_event or "Finished"),
    ]
    for title, key in (
        ("Findings", "findings"),
        ("Evidence", "evidence_refs"),
        ("Risks", "risks"),
        ("Failed sources", "failed_sources"),
    ):
        values = [str(item) for item in (payload.get(key) or []) if str(item).strip()]
        if values:
            lines.append(f"{title}:")
            lines.extend(f"- {item}" for item in values[:8])
    if payload.get("recommended_next_action"):
        lines.append(f"Next: {payload['recommended_next_action']}")
    lines.append(f"Result: {record.result_ref}")
    lines.append(f"Transcript: {record.transcript_ref}")
    return "\n".join(lines)

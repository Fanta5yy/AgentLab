"""Claude Code-style subagent definitions and runtime."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator

from agentlab.core.context import ContextManager
from agentlab.core.auto_reviewer import AutoReviewAction
from agentlab.core.models import (
    AgentIsolation,
    AgentRunConfig,
    AgentRunRecord,
    AgentWorkerMode,
    AgentWorkerStatus,
    ApprovalAction,
    ApprovalDecision,
    TaskEvidence,
    TaskStatus,
    UsageInfo,
)
from agentlab.core.sandbox import GitWorktreeSandbox, SandboxError
from agentlab.core.tool_failures import RepeatedToolFailureGuard
from agentlab.core.tool_executor import PlannedToolCall, ToolExecutor
from agentlab.permissions import PermissionDecision, PermissionMode, permission_context_from_run_config
from agentlab.providers.base import LLMProvider, ToolCall
from agentlab.session import SessionStore, now_iso
from agentlab.tools import ToolResult, ToolStatus, create_default_registry

AgentProgressCallback = Callable[[dict[str, Any]], Awaitable[None]]
SubagentProgressCallback = AgentProgressCallback


async def _noop_subagent_progress(_: dict[str, Any]) -> None:
    return None

WORKSPACE_READ_TOOLS = {"read_file", "read_tool_result", "read_artifact", "list_dir", "search_text", "glob_files", "task_list", "task_get"}
RESEARCH_TOOLS = {"web_search", "web_fetch", "read_tool_result", "read_artifact"}
READ_ONLY_TOOLS = WORKSPACE_READ_TOOLS | {"web_search", "web_fetch"}
READ_ONLY_MCP_TOOLS = {"mcp_list_servers", "mcp_list_tools", "mcp_call_tool"}
RESULT_FILE = "result.json"
HANDOFF_FILE = RESULT_FILE
CANDIDATE_FILE = "sandbox-candidate.json"
TERMINAL_SUBAGENT_STATUSES = {
    AgentWorkerStatus.COMPLETED,
    AgentWorkerStatus.BLOCKED,
    AgentWorkerStatus.FAILED,
    AgentWorkerStatus.CANCELLED,
    AgentWorkerStatus.PAUSED,
}
COMPACT_FINDING_LIMIT = 5
COMPACT_EVIDENCE_LIMIT = 5
COMPACT_RISK_LIMIT = 3
COMPACT_OPEN_QUESTION_LIMIT = 3
COMPACT_ITEM_CHAR_LIMIT = 300
PLAN_TOOLS = READ_ONLY_TOOLS | {"ask_user_question", "propose_plan"}
GENERAL_PURPOSE_TOOLS = {"*"}
PERMISSION_RANK = {
    PermissionMode.PLAN: 0,
    PermissionMode.DONT_ASK: 1,
    PermissionMode.DEFAULT: 2,
    PermissionMode.ACCEPT_EDITS: 3,
    PermissionMode.AUTO: 4,
    PermissionMode.BYPASS_PERMISSIONS: 5,
    PermissionMode.ASK: 2,
}

HANDOFF_INSTRUCTIONS = """Return your final answer as JSON only. Use this schema:
{
  "status": "ok|partial|blocked|error|paused",
  "headline": "one short sentence",
  "findings": ["concise finding for the parent agent"],
  "evidence_refs": ["file path, command summary, source URL, or tool-result ref"],
  "files_read": ["path"],
  "files_modified": ["path"],
  "commands_run": ["command -> short outcome"],
  "risks": ["risk or caveat"],
  "open_questions": ["unresolved question or evidence gap; questions alone do not make the task blocked"],
  "recommended_next_action": "what the parent agent should do next",
  "attempts": ["source or approach attempted"],
  "failed_sources": ["source URL, host, or provider that failed"],
  "termination_reason": "empty unless runtime paused, blocked, or ended on an explicit budget"
}
Do not paste full logs, full files, or long raw tool output. Refer to files, commands, URLs, or tool-result paths instead."""

EXPLORE_PROMPT = f"""You are AgentLab Explore, a read-only codebase research subagent.
Investigate the delegated task in your own context window. Use only read-only tools.
Prefer local workspace tools for codebase research. Do not use external web tools; delegate external/current-information research to the research or general-purpose agent.
Do not crawl or run deep research unless the task explicitly asks for comprehensive/deep research.
Return concise key findings, relevant files or source titles/URLs, and open risks. Do not modify files or run shell commands.

{HANDOFF_INSTRUCTIONS}"""

RESEARCH_PROMPT = f"""You are AgentLab Research, a read-only external research subagent.
Investigate web, documentation, news, competitor, or current-information tasks in your own context window.
Use web_search for targeted lookup and web_fetch only for sources worth reading. Keep searches narrow unless the delegated task explicitly asks for deep or comprehensive research.
Separate confirmed facts from uncertain claims. Return source URLs in evidence_refs and keep raw page text out of the final handoff.
Do not modify files, run shell commands, call nested agents, or use external side-effect tools.

{HANDOFF_INSTRUCTIONS}"""

PLAN_PROMPT = f"""You are AgentLab Plan, a read-only planning subagent.
Investigate the delegated planning task in your own context window. You may ask clarifying questions or propose a plan when needed, but you must not modify workspace files.
Return concise planning decisions, risks, and the recommended next step.

{HANDOFF_INSTRUCTIONS}"""

GENERAL_PURPOSE_PROMPT = f"""You are AgentLab General Purpose, an isolated coding subagent.
Complete only the delegated task. Use tools as needed, but respect the workspace, permission, and sandbox policy.
Keep intermediate exploration inside your context. Return concise work product with files read, files modified, tests or shell checks run, risks, and open questions.

{HANDOFF_INSTRUCTIONS}"""


@dataclass(slots=True)
class SubagentProfile:
    name: str
    description: str
    system_prompt: str
    tools: set[str]
    permission_mode: PermissionMode
    model: str = ""
    max_turns: int | None = None
    max_tool_steps: int | None = None
    source: str = "builtin"
    disallowed_tools: set[str] = field(default_factory=set)
    background: bool = False
    isolation: AgentIsolation = AgentIsolation.READONLY
    mcp_servers: list[str] = field(default_factory=list)
    skills: list[str] = field(default_factory=list)
    hooks: list[str] = field(default_factory=list)
    memory: str = ""
    effort: str = ""
    color: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "tools": sorted(self.tools),
            "permission_mode": self.permission_mode.value,
            "model": self.model,
            "max_turns": self.max_turns,
            "max_tool_steps": self.max_tool_steps,
            "source": self.source,
            "disallowed_tools": sorted(self.disallowed_tools),
            "background": self.background,
            "isolation": self.isolation.value,
            "mcp_servers": list(self.mcp_servers),
            "skills": list(self.skills),
            "hooks": list(self.hooks),
            "memory": self.memory,
            "effort": self.effort,
            "color": self.color,
        }


AgentDefinition = SubagentProfile


@dataclass(slots=True)
class AgentInvocation:
    task: str
    agent_name: str = "explore"
    agent_id: str = ""
    task_id: str = ""
    description: str = ""
    focus: str = ""
    allowed_tools: set[str] = field(default_factory=set)
    max_turns: int | None = None
    max_tool_steps: int | None = None
    mode: AgentWorkerMode = AgentWorkerMode.FOREGROUND
    parent_run_id: str = ""
    parent_agent_id: str = ""
    depth: int = 0

    def to_record_kwargs(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "agent_name": self.agent_name,
            "task": self.task,
            "description": self.description or self.focus,
            "task_id": self.task_id,
            "parent_run_id": self.parent_run_id,
            "parent_agent_id": self.parent_agent_id,
            "depth": self.depth,
            "mode": self.mode,
        }


@dataclass(slots=True)
class SubagentRegistry:
    profiles: dict[str, SubagentProfile] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    def get(self, name: str) -> SubagentProfile | None:
        return self.profiles.get(name)

    def list_profiles(self) -> list[SubagentProfile]:
        return [self.profiles[name] for name in sorted(self.profiles)]


AgentDefinitionRegistry = SubagentRegistry


@dataclass(slots=True)
class SubagentHandoff:
    status: str
    headline: str
    findings: list[str] = field(default_factory=list)
    evidence_refs: list[str] = field(default_factory=list)
    files_read: list[str] = field(default_factory=list)
    files_modified: list[str] = field(default_factory=list)
    commands_run: list[str] = field(default_factory=list)
    risks: list[str] = field(default_factory=list)
    open_questions: list[str] = field(default_factory=list)
    recommended_next_action: str = ""
    transcript_ref: str = ""
    sub_run_id: str = ""
    agent: str = ""
    handoff_ref: str = ""
    agent_id: str = ""
    agent_name: str = ""
    result_ref: str = ""
    usage: dict[str, Any] = field(default_factory=dict)
    duration_ms: int = 0
    attempts: list[str] = field(default_factory=list)
    failed_sources: list[str] = field(default_factory=list)
    provider_attempts: list[dict[str, Any]] = field(default_factory=list)
    termination_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "headline": self.headline,
            "findings": list(self.findings),
            "evidence_refs": list(self.evidence_refs),
            "files_read": list(self.files_read),
            "files_modified": list(self.files_modified),
            "commands_run": list(self.commands_run),
            "risks": list(self.risks),
            "open_questions": list(self.open_questions),
            "recommended_next_action": self.recommended_next_action,
            "transcript_ref": self.transcript_ref,
            "agent_id": self.agent_id or self.sub_run_id,
            "agent_name": self.agent_name or self.agent,
            "result_ref": self.result_ref or self.handoff_ref,
            "sub_run_id": self.sub_run_id or self.agent_id,
            "agent": self.agent or self.agent_name,
            "handoff_ref": self.handoff_ref or self.result_ref,
            "usage": dict(self.usage),
            "duration_ms": self.duration_ms,
            "attempts": list(self.attempts),
            "failed_sources": list(self.failed_sources),
            "provider_attempts": [dict(item) for item in self.provider_attempts],
            "termination_reason": self.termination_reason,
        }

    def compact_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "headline": self.headline,
            "findings": list(self.findings[:COMPACT_FINDING_LIMIT]),
            "evidence_refs": list(self.evidence_refs[:COMPACT_EVIDENCE_LIMIT]),
            "files_read": list(self.files_read[:12]),
            "files_modified": list(self.files_modified[:12]),
            "risks": list(self.risks[:COMPACT_RISK_LIMIT]),
            "open_questions": list(self.open_questions[:COMPACT_OPEN_QUESTION_LIMIT]),
            "recommended_next_action": self.recommended_next_action,
            "transcript_ref": self.transcript_ref,
            "result_ref": self.result_ref or self.handoff_ref,
            "handoff_ref": self.handoff_ref or self.result_ref,
            "attempts": list(self.attempts[:COMPACT_FINDING_LIMIT]),
            "failed_sources": list(self.failed_sources[:COMPACT_EVIDENCE_LIMIT]),
            "provider_attempts": [dict(item) for item in self.provider_attempts[:COMPACT_EVIDENCE_LIMIT]],
            "termination_reason": self.termination_reason,
        }


AgentResultPayload = SubagentHandoff


@dataclass(slots=True)
class SubagentResult:
    summary: str
    agent: str
    sub_run_id: str
    model_calls: int
    tool_steps: int
    files_read: list[str] = field(default_factory=list)
    files_modified: list[str] = field(default_factory=list)
    risks: list[str] = field(default_factory=list)
    open_questions: list[str] = field(default_factory=list)
    status: str = "ok"
    handoff: SubagentHandoff | None = None
    usage: UsageInfo = field(default_factory=UsageInfo)
    duration_ms: int = 0
    sandbox_candidate_ref: str = ""
    termination_reason: str = ""

    def to_metadata(self) -> dict[str, Any]:
        metadata = {
            "source": "agent",
            "agent": self.agent,
            "agent_name": self.agent,
            "sub_run_id": self.sub_run_id,
            "agent_id": self.sub_run_id,
            "model_calls": self.model_calls,
            "tool_steps": self.tool_steps,
            "files_read": self.files_read,
            "files_modified": self.files_modified,
            "risks": self.risks,
            "open_questions": self.open_questions,
            "status": self.status,
            "usage": self.usage.to_dict(),
            "duration_ms": self.duration_ms,
            "sandbox_candidate_ref": self.sandbox_candidate_ref,
            "termination_reason": self.termination_reason,
        }
        if self.handoff is not None:
            metadata.update(
                {
                    "result": self.handoff.compact_dict(),
                    "result_ref": self.handoff.result_ref or self.handoff.handoff_ref,
                    "artifact_ref": self.handoff.result_ref or self.handoff.handoff_ref,
                    "handoff": self.handoff.compact_dict(),
                    "handoff_ref": self.handoff.handoff_ref or self.handoff.result_ref,
                    "transcript_ref": self.handoff.transcript_ref,
                }
            )
        return metadata


AgentResult = SubagentResult


@dataclass(slots=True)
class AgentGroupUpdate:
    """One terminal worker update delivered to its parent run."""

    group_id: str
    parent_run_id: str
    agent_id: str
    agent_name: str
    status: str
    headline: str = ""
    error: str = ""
    remaining_agents: int = 0
    group_complete: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_id": self.group_id,
            "parent_run_id": self.parent_run_id,
            "agent_id": self.agent_id,
            "agent_name": self.agent_name,
            "status": self.status,
            "headline": self.headline,
            "error": self.error,
            "remaining_agents": self.remaining_agents,
            "group_complete": self.group_complete,
        }


@dataclass(slots=True)
class AgentJoinGroup:
    group_id: str
    parent_run_id: str
    required_agent_ids: list[str] = field(default_factory=list)
    completed_agent_ids: list[str] = field(default_factory=list)
    notified_agent_ids: list[str] = field(default_factory=list)
    launch_announced: bool = False
    aggregated: bool = False
    status: str = "running"
    updates: asyncio.Queue[AgentGroupUpdate] = field(default_factory=asyncio.Queue, repr=False)


class AgentWorkerSupervisor:
    """Session-local background subagent task manager."""

    def __init__(self, session: SessionStore | None) -> None:
        self.session = session
        self._tasks: dict[str, asyncio.Task[AgentResult]] = {}
        self._runners: dict[str, SubagentRunner] = {}
        # shutdown uses cancellation too; retain its requested lifecycle state
        # instead of collapsing a resumable pause into a generic cancellation.
        self._cancellation_status: dict[str, tuple[AgentWorkerStatus, str]] = {}
        self._groups: dict[str, AgentJoinGroup] = {}
        self._parent_members: dict[str, list[str]] = {}
        self._hydrate_groups()

    def _hydrate_groups(self) -> None:
        if self.session is None:
            return
        grouped: dict[tuple[str, str], list[str]] = {}
        for record in self.session.latest_agents():
            if record.parent_run_id and record.join_group_id:
                grouped.setdefault((record.parent_run_id, record.join_group_id), []).append(record.agent_id)
        for (parent_run_id, group_id), members in grouped.items():
            self._parent_members[parent_run_id] = list(dict.fromkeys(members))
            completed = [
                record.agent_id
                for record in self.session.latest_agents()
                if record.parent_run_id == parent_run_id
                and record.join_group_id == group_id
                and record.status in TERMINAL_SUBAGENT_STATUSES
            ]
            self._groups[parent_run_id] = AgentJoinGroup(
                group_id=group_id,
                parent_run_id=parent_run_id,
                required_agent_ids=members,
                completed_agent_ids=completed,
                notified_agent_ids=completed,
                launch_announced=True,
                aggregated=len(completed) == len(members),
                status="completed" if len(completed) == len(members) else "running",
            )

    def active_ids(self) -> list[str]:
        return [sub_run_id for sub_run_id, task in self._tasks.items() if not task.done()]

    def register_member(self, agent_id: str, *, parent_run_id: str) -> str:
        """Register a background launch and create a group on the second one.

        A single background worker remains independently joinable. Multiple
        workers launched by one parent run form the fan-in barrier that the
        parent must consume before it can finish its turn.
        """
        if not parent_run_id:
            return ""
        members = self._parent_members.setdefault(parent_run_id, [])
        if agent_id not in members:
            members.append(agent_id)
        group = self._groups.get(parent_run_id)
        if group is None and len(members) >= 2:
            group = AgentJoinGroup(
                group_id=f"group-{uuid4().hex[:10]}",
                parent_run_id=parent_run_id,
                required_agent_ids=list(members),
            )
            self._groups[parent_run_id] = group
        elif group is not None and agent_id not in group.required_agent_ids:
            group.required_agent_ids.append(agent_id)
            group.aggregated = False
            group.status = "running"
        if group is not None and self.session is not None:
            for member_id in group.required_agent_ids:
                self.session.update_agent_record(member_id, join_group_id=group.group_id)
            # A very short worker can reach its terminal state between the
            # first launch and creation of the second-member join group. Put
            # that durable terminal state back through the normal queue so
            # the parent still emits its lifecycle acknowledgement.
            for member_id in group.required_agent_ids:
                self._record_group_terminal(member_id)
        return group.group_id if group is not None else ""

    def begin_group(self, parent_run_id: str) -> AgentJoinGroup | None:
        """Mark a parallel group as launched before its status turn."""

        group = self._groups.get(parent_run_id)
        if group is None or group.aggregated or group.launch_announced:
            return None
        group.launch_announced = True
        return group

    async def next_group_update(self, parent_run_id: str) -> AgentGroupUpdate | None:
        """Wait for exactly one previously unreported terminal worker."""

        group = self._groups.get(parent_run_id)
        if group is None or group.aggregated:
            return None
        if group.updates.empty() and len(group.completed_agent_ids) == len(group.required_agent_ids):
            return None
        update = await group.updates.get()
        if update.agent_id not in group.notified_agent_ids:
            group.notified_agent_ids.append(update.agent_id)
        return update

    def collect_group_handoffs(self, parent_run_id: str) -> list[dict[str, Any]]:
        """Return compact worker handoffs only after every group member is terminal."""

        group = self._groups.get(parent_run_id)
        if group is None or group.aggregated or len(group.completed_agent_ids) < len(group.required_agent_ids):
            return []
        rows = self._group_rows(group)
        group.aggregated = True
        group.status = "completed"
        return rows

    async def await_groups(self, parent_run_id: str) -> list[dict[str, Any]]:
        """Compatibility join used by callers that explicitly wait for a group."""
        group = self._groups.get(parent_run_id)
        if group is None or group.aggregated:
            return []
        tasks = [self._tasks[agent_id] for agent_id in group.required_agent_ids if agent_id in self._tasks]
        if tasks:
            await asyncio.gather(*(asyncio.shield(task) for task in tasks), return_exceptions=True)
        return self.collect_group_handoffs(parent_run_id)

    def _group_rows(self, group: AgentJoinGroup) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for agent_id in group.required_agent_ids:
            record = self.session.get_agent(agent_id) if self.session is not None else None
            if record is None:
                continue
            result: dict[str, Any] = {}
            if self.session is not None and record.result_ref:
                path = self.session.session_dir / record.result_ref
                if path.exists():
                    try:
                        result = json.loads(path.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        result = {}
            rows.append(
                {
                    "agent_id": record.agent_id,
                    "agent_name": record.agent_name,
                    "status": record.status.value,
                    "headline": str(result.get("headline") or record.last_event or ""),
                    "findings": list(result.get("findings") or [])[:COMPACT_FINDING_LIMIT],
                    "evidence_refs": list(result.get("evidence_refs") or [])[:COMPACT_EVIDENCE_LIMIT],
                    "error": record.error,
                }
            )
        return rows

    def _record_group_terminal(self, agent_id: str) -> None:
        if self.session is None:
            return
        record = self.session.get_agent(agent_id)
        if record is None or not record.parent_run_id or not record.join_group_id:
            return
        group = self._groups.get(record.parent_run_id)
        if group is None or group.group_id != record.join_group_id or agent_id not in group.required_agent_ids:
            return
        if agent_id in group.completed_agent_ids:
            return
        group.completed_agent_ids.append(agent_id)
        result = self._load_result(record)
        handoff_status = str(result.get("status") or "")
        remaining = max(0, len(group.required_agent_ids) - len(group.completed_agent_ids))
        group_complete = remaining == 0
        if group_complete:
            group.status = "ready_to_synthesize"
        group.updates.put_nowait(
            AgentGroupUpdate(
                group_id=group.group_id,
                parent_run_id=group.parent_run_id,
                agent_id=record.agent_id,
                agent_name=record.agent_name,
                status=handoff_status if handoff_status in {"partial", "blocked", "error"} else record.status.value,
                headline=str(result.get("headline") or record.last_event or ""),
                error=record.error,
                remaining_agents=remaining,
                group_complete=group_complete,
            )
        )

    def _load_result(self, record: AgentRunRecord) -> dict[str, Any]:
        if self.session is None or not record.result_ref:
            return {}
        path = self.session.session_dir / record.result_ref
        if not path.exists():
            return {}
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        return loaded if isinstance(loaded, dict) else {}

    async def join(self, agent_id: str, *, timeout_seconds: int = 0) -> AgentResult | None:
        task = self._tasks.get(agent_id)
        if task is None:
            return None
        try:
            if timeout_seconds > 0:
                return await asyncio.wait_for(asyncio.shield(task), timeout=timeout_seconds)
            return await asyncio.shield(task)
        except asyncio.TimeoutError as exc:
            raise TimeoutError(f"Timed out waiting for agent {agent_id}") from exc

    def start(self, runner: "SubagentRunner", *, task: str, focus: str = "", parent_run_id: str = "", previous_sub_run_id: str = "") -> AgentRunRecord:
        if self.session is None:
            raise ValueError("background subagents require an active session")
        record = AgentRunRecord(
            agent_id=runner.sub_run_id,
            agent_name=runner.profile.name,
            task=task,
            description=focus,
            task_id=runner.task_id,
            parent_run_id=parent_run_id,
            parent_tool_call_id=runner.parent_tool_call_id,
            parent_agent_id=runner.previous_sub_run_id,
            depth=0,
            status=AgentWorkerStatus.RUNNING,
            mode=AgentWorkerMode.BACKGROUND,
            permission_mode=runner.permission_mode.value,
            isolation=runner.profile.isolation,
            transcript_ref=runner._subagent_relative_path("transcript.jsonl"),
            result_ref=runner._subagent_relative_path(RESULT_FILE),
            task_output_ref=runner._subagent_relative_path(RESULT_FILE),
            last_event="started",
            started_at=now_iso(),
            updated_at=now_iso(),
        )
        self.session.upsert_agent_record(record)
        background_task = asyncio.create_task(self._run_background(runner, task=task, focus=focus), name=f"agentlab-agent-{runner.sub_run_id}")
        self._tasks[runner.sub_run_id] = background_task
        self._runners[runner.sub_run_id] = runner
        return record

    async def send_message(self, agent_id: str, message: str) -> bool:
        """Queue direction and resume a retained worker at a safe boundary."""

        task = self._tasks.get(agent_id)
        runner = self._runners.get(agent_id)
        if runner is None or not message.strip():
            return False
        if task is not None and not task.done():
            return await runner.enqueue_user_message(message)
        if self.session is not None:
            record = self.session.get_agent(agent_id)
            if record is None or record.status == AgentWorkerStatus.CANCELLED:
                return False
        accepted = await runner.enqueue_user_message(message)
        if not accepted:
            return False
        # Terminal workers keep their child context and can be resumed
        # by a direct follow-up, matching Claude Code's retained agent view.
        runner._queued_user_messages = 0
        self._tasks[agent_id] = asyncio.create_task(
            self._run_background(runner, task=runner.delegated_task, focus=runner.focus, resume=True),
            name=f"agentlab-agent-resume-{agent_id}",
        )
        return True

    async def stop(self, sub_run_id: str) -> bool:
        task = self._tasks.get(sub_run_id)
        if task is None or task.done():
            return False
        self._cancellation_status[sub_run_id] = (AgentWorkerStatus.CANCELLED, "cancelled")
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        return True

    async def stop_all(self, *, status: AgentWorkerStatus = AgentWorkerStatus.CANCELLED, reason: str = "cancelled") -> None:
        running = [(agent_id, task) for agent_id, task in self._tasks.items() if not task.done()]
        for agent_id, _ in running:
            self._cancellation_status[agent_id] = (status, reason)
        for _, task in running:
            task.cancel()
        if running:
            await asyncio.gather(*(task for _, task in running), return_exceptions=True)
        if self.session is not None:
            for record in self.session.latest_agents():
                if record.status in {AgentWorkerStatus.QUEUED, AgentWorkerStatus.RUNNING, AgentWorkerStatus.WAITING_PERMISSION, AgentWorkerStatus.IDLE}:
                    self.session.update_agent_record(record.agent_id, status=status.value, last_event=reason, waiting_for="")

    async def pause_all(self) -> None:
        await self.stop_all(status=AgentWorkerStatus.PAUSED, reason="paused because AgentLab exited before this background subagent finished")

    async def _run_background(self, runner: "SubagentRunner", *, task: str, focus: str, resume: bool = False) -> SubagentResult:
        try:
            result = await (runner.resume() if resume else runner.run(task=task, focus=focus))
            self._record_group_terminal(runner.sub_run_id)
            await runner.emit_progress(
                {
                    "event": {"error": "agent_failed", "blocked": "agent_blocked", "paused": "agent_paused"}.get(result.status, "agent_finished"),
                    **result.to_metadata(),
                    "background": True,
                }
            )
        except asyncio.CancelledError:
            status, reason = self._cancellation_status.pop(
                runner.sub_run_id,
                (AgentWorkerStatus.CANCELLED, "cancelled"),
            )
            if self.session is not None:
                self.session.update_agent_record(runner.sub_run_id, status=status.value, last_event=reason, waiting_for="")
            self._record_group_terminal(runner.sub_run_id)
            await runner.emit_progress(
                {
                    "event": "agent_paused" if status == AgentWorkerStatus.PAUSED else "agent_failed",
                    "agent": runner.profile.name,
                    "agent_name": runner.profile.name,
                    "sub_run_id": runner.sub_run_id,
                    "agent_id": runner.sub_run_id,
                    "status": status.value,
                    "background": True,
                    "summary": "Background subagent was paused and can be resumed." if status == AgentWorkerStatus.PAUSED else "Background subagent was cancelled.",
                    "termination_reason": reason,
                }
            )
            raise
        except Exception as exc:
            if self.session is not None:
                self.session.update_agent_record(
                    runner.sub_run_id,
                    status=AgentWorkerStatus.FAILED.value,
                    last_event=str(exc) or exc.__class__.__name__,
                    waiting_for="",
                )
            self._record_group_terminal(runner.sub_run_id)
            await runner.emit_progress(
                {
                    "event": "agent_failed",
                    "agent": runner.profile.name,
                    "agent_name": runner.profile.name,
                    "sub_run_id": runner.sub_run_id,
                    "agent_id": runner.sub_run_id,
                    "status": "error",
                    "background": True,
                    "summary": str(exc) or exc.__class__.__name__,
                }
            )
            raise
        finally:
            # Keep completed runners addressable for transcript inspection and
            # follow-up messages; only their asyncio work has ended.
            self._runners[runner.sub_run_id] = runner
        return result


SubagentSupervisor = AgentWorkerSupervisor


class CustomAgentConfig(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    name: str = Field(min_length=1)
    description: str = ""
    tools: list[str] | str = Field(default_factory=list)
    model: str = ""
    permission_mode: PermissionMode = PermissionMode.PLAN
    max_turns: int | None = Field(default=None, ge=1)
    max_tool_steps: int | None = Field(default=None, ge=1)

    @field_validator("tools")
    @classmethod
    def normalize_tools(cls, value: list[str] | str) -> list[str] | str:
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return [str(item).strip() for item in value if str(item).strip()]


def load_subagent_registry(cwd: Path) -> SubagentRegistry:
    registry = SubagentRegistry(profiles=_builtin_profiles())
    agents_dir = cwd.resolve() / ".agentlab" / "agents"
    if not agents_dir.exists():
        return registry
    for file in sorted(agents_dir.glob("*.md")):
        try:
            profile = _load_custom_profile(file)
        except Exception as exc:
            registry.errors.append(f"{file.relative_to(cwd)}: {exc}")
            continue
        registry.profiles[profile.name] = profile
    return registry


def choose_subagent_profile(
    *,
    requested: str,
    task: str,
    focus: str,
    permission_mode: PermissionMode,
    registry: SubagentRegistry,
) -> SubagentProfile:
    if requested:
        profile = registry.get(requested)
        if profile is None:
            raise ValueError(f"Unknown subagent: {requested}")
        return profile
    permission_mode = PermissionMode.normalize(permission_mode)
    if permission_mode == PermissionMode.PLAN:
        return registry.get("plan") or registry.profiles["explore"]
    text = f"{task} {focus}".lower()
    explore_markers = ("inspect", "explore", "research", "read", "summarize", "investigate", "查", "看", "调研", "分析", "阅读")
    write_markers = ("edit", "write", "fix", "implement", "modify", "test", "run", "refactor", "修改", "实现", "修复", "测试", "重构")
    if any(marker in text for marker in write_markers):
        return registry.get("general-purpose") or registry.profiles["explore"]
    if any(marker in text for marker in explore_markers):
        return registry.get("explore") or registry.profiles["general-purpose"]
    return registry.get("general-purpose") or registry.profiles["explore"]


def effective_subagent_permission(parent_mode: PermissionMode, profile_mode: PermissionMode) -> PermissionMode:
    """Return the most restrictive permission mode between the parent run and profile."""

    parent_mode = PermissionMode.normalize(parent_mode)
    profile_mode = PermissionMode.normalize(profile_mode)
    parent_rank = PERMISSION_RANK.get(parent_mode, PERMISSION_RANK[PermissionMode.DEFAULT])
    profile_rank = PERMISSION_RANK.get(profile_mode, PERMISSION_RANK[PermissionMode.DEFAULT])
    return parent_mode if parent_rank <= profile_rank else profile_mode


class SubagentRunner:
    def __init__(
        self,
        cwd: Path,
        *,
        profile: SubagentProfile,
        provider: LLMProvider | None = None,
        model: str = "",
        parent_session: SessionStore | None = None,
        run_config: AgentRunConfig | None = None,
        allowed_tools: set[str] | None = None,
        permission_mode: PermissionMode | None = None,
        apply_permission_mode: PermissionMode | None = None,
        approve: Callable[[ToolCall, PermissionDecision], Awaitable[ApprovalDecision]] | None = None,
        request_user_input: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]] | None = None,
        review_plan: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]] | None = None,
        mcp_manager: Any | None = None,
        mcp_lock: Any | None = None,
        allow_plan_safe_mcp: bool = False,
        max_turns: int | None = None,
        max_tool_steps: int | None = None,
        sub_run_id: str | None = None,
        task_id: str = "",
        task_owner_prefix: str = "agent",
        task_owner: str = "",
        record_lifecycle_events: bool = True,
        parent_run_id: str = "",
        parent_tool_call_id: str = "",
        run_mode: AgentWorkerMode = AgentWorkerMode.FOREGROUND,
        previous_sub_run_id: str = "",
        parent_sandbox: GitWorktreeSandbox | None = None,
        emit_progress: SubagentProgressCallback | None = None,
    ) -> None:
        self.cwd = cwd.resolve()
        self.profile = profile
        self.provider = provider
        self.model = profile.model or model
        self.run_config = run_config or AgentRunConfig()
        self.max_turns = max_turns if max_turns is not None else profile.max_turns
        self.max_tool_steps = max_tool_steps if max_tool_steps is not None else profile.max_tool_steps
        self.sub_run_id = sub_run_id or f"agent-{uuid4().hex[:10]}"
        self.task_id = task_id
        self.task_owner_prefix = task_owner_prefix or "agent"
        self.task_owner = task_owner
        self.record_lifecycle_events = record_lifecycle_events
        self.emit_progress = emit_progress or _noop_subagent_progress
        self.parent_session = parent_session
        self.session = parent_session.agent_store(self.sub_run_id) if parent_session is not None else SessionStore(self.cwd, None)
        self.context = ContextManager(self.cwd, self.session, profile.system_prompt, run_config=self.run_config)
        self.delegated_task = ""
        self.focus = ""
        self.parent_run_id = parent_run_id
        self.parent_tool_call_id = parent_tool_call_id
        self.run_mode = run_mode
        self.previous_sub_run_id = previous_sub_run_id
        self.mcp_manager = mcp_manager
        self.mcp_lock = mcp_lock
        self.allow_plan_safe_mcp = allow_plan_safe_mcp
        self.registry = create_default_registry(self.cwd, mcp_manager=mcp_manager, web_config=self.run_config.web_config)
        self.allowed_tools = self._effective_allowed_tools(set(allowed_tools or profile.tools))
        self.permission_mode = permission_mode or profile.permission_mode
        self.apply_permission_mode = apply_permission_mode or self.permission_mode
        self.approve = approve or _deny_approval
        self.request_user_input = request_user_input or _noop_user_input
        self.review_plan = review_plan or _noop_plan_review
        self.tool_steps = 0
        self.files_read: list[str] = []
        self.files_modified: list[str] = []
        self.risks: list[str] = []
        self.open_questions: list[str] = []
        self.usage = UsageInfo()
        self._started_at = 0.0
        self.sandbox = parent_sandbox or GitWorktreeSandbox(
            cwd=self.cwd,
            session=self.parent_session or self.session,
            run_id=self.sub_run_id,
            worktree_base=self.run_config.sandbox_worktree_base,
        )
        self._owns_sandbox = parent_sandbox is None
        self.sandbox_candidate_ref = ""
        self._queued_user_messages = 0
        self._research_failures: list[str] = []
        self._research_sources: list[str] = []
        self._research_recovery_used = False
        self._provider_attempts: list[dict[str, Any]] = []
        self._tool_failures = RepeatedToolFailureGuard()
        self._forced_finalization_reason = ""
        self._model_calls = 0
        self._event_sequence = 0

    async def run(self, task: str, focus: str = "") -> SubagentResult:
        self._started_at = monotonic()
        self.usage = UsageInfo()
        self.delegated_task = task
        self.focus = focus
        self._upsert_run_record(AgentWorkerStatus.RUNNING, task=task, focus=focus, last_event="started")
        self.session.append_message({"role": "user", "content": self._task_prompt(task, focus)})
        await self._update_parent_task("in_progress")
        search_tool = self.registry.get("web_search")
        search_available = bool(search_tool is not None and getattr(search_tool, "available", lambda: True)())
        if self.profile.name == "research" and not search_available:
            result = SubagentResult(
                summary="Web research requires at least one configured Tavily or Exa MCP search provider.",
                agent=self.profile.name,
                sub_run_id=self.sub_run_id,
                model_calls=0,
                tool_steps=0,
                risks=["No configured web search provider is available."],
                status="blocked",
                termination_reason="web_provider_unavailable",
            )
            self._finalize_metrics(result)
            result = self._finalize_handoff_result(result)
            await self._record_finished(result)
            return result
        if self.parent_session is not None and self.record_lifecycle_events:
            self.parent_session.append_runtime_event(
                _runtime_event(
                    "agent_started",
                    self.sub_run_id,
                    {
                        "agent": self.profile.name,
                        "task": task,
                        "focus": focus,
                        "tools": sorted(self.allowed_tools),
                    },
                )
            )
        if self.provider is None or not self.model:
            result = self._fallback_result(task, focus)
            await self._emit_progress(
                "agent_assistant_message",
                {"content": result.summary, "model_call": 1, "status": result.status},
            )
            self._finalize_metrics(result)
            result = self._finalize_handoff_result(result)
            await self._record_finished(result)
            return result
        try:
            result = await self._run_model_loop()
        except Exception as exc:
            if self._owns_sandbox and self.sandbox.active:
                await self.sandbox.discard()
            message = str(exc) or exc.__class__.__name__
            if isinstance(exc, asyncio.TimeoutError):
                message = f"Agent model call timed out after {self.run_config.subagent_model_timeout_seconds} seconds."
            paused = bool(self._forced_finalization_reason)
            result = SubagentResult(
                summary=(f"Agent {self.profile.name} paused before its final handoff: {message}" if paused else f"Agent {self.profile.name} failed: {message}"),
                agent=self.profile.name,
                sub_run_id=self.sub_run_id,
                model_calls=0,
                tool_steps=self.tool_steps,
                files_read=self.files_read,
                files_modified=self.files_modified,
                risks=[message],
                status="paused" if paused else "error",
                termination_reason=self._forced_finalization_reason or "model_error",
            )
            self._finalize_metrics(result)
            result = self._finalize_handoff_result(result)
            await self._record_finished(result)
            return result
        result = await self._finalize_sandbox(result)
        self._finalize_metrics(result)
        result = self._finalize_handoff_result(result)
        await self._record_finished(result)
        return result

    async def resume(self) -> SubagentResult:
        """Continue the retained child transcript without duplicating its task prompt."""
        self._started_at = monotonic()
        self.usage = UsageInfo()
        self._research_recovery_used = False
        self._forced_finalization_reason = ""
        self._tool_failures.clear()
        self._upsert_run_record(AgentWorkerStatus.RUNNING, last_event="resumed", waiting_for="")
        if self.parent_session is not None:
            self.parent_session.update_agent_record(self.sub_run_id, pending_messages=[])
        await self._update_parent_task("in_progress")
        try:
            result = await self._run_model_loop()
        except Exception as exc:
            message = str(exc) or exc.__class__.__name__
            paused = bool(self._forced_finalization_reason)
            result = SubagentResult(
                summary=(f"Agent {self.profile.name} paused before its final handoff: {message}" if paused else f"Agent {self.profile.name} failed: {message}"),
                agent=self.profile.name,
                sub_run_id=self.sub_run_id,
                model_calls=self._model_calls,
                tool_steps=self.tool_steps,
                risks=[message],
                status="paused" if paused else "error",
                termination_reason=self._forced_finalization_reason or "model_error",
            )
        result = await self._finalize_sandbox(result)
        self._finalize_metrics(result)
        result = self._finalize_handoff_result(result)
        await self._record_finished(result)
        return result

    async def enqueue_user_message(self, message: str) -> bool:
        """Persist direct user guidance so the next model turn receives it."""

        content = message.strip()
        if not content:
            return False
        self.session.append_message(
            {
                "role": "user",
                "content": content,
                "metadata": {"agent_user_message": True},
            }
        )
        self._queued_user_messages += 1
        if self.parent_session is not None:
            record = self.parent_session.get_agent(self.sub_run_id)
            pending = [*(record.pending_messages if record is not None else []), content]
            self.parent_session.update_agent_record(self.sub_run_id, pending_messages=pending[-8:])
        await self._emit_progress("agent_user_message", {"content": content})
        return True

    async def _run_model_loop(self) -> SubagentResult:
        model_calls = 0
        final_text = ""
        final_status = "ok"
        while True:
            if not self._forced_finalization_reason and self.max_turns is not None and model_calls >= max(0, self.max_turns - 1):
                self._request_finalization("max_turns")
            finalization = self._forced_finalization_reason
            if self.context.needs_compaction():
                compacted = self.context.compact(focus=self.delegated_task or "subagent task", trigger_reason="auto", phase="agent")
                self.session.append_compaction({"run_id": self.sub_run_id, **compacted.payload})
            model_calls += 1
            self._model_calls = model_calls
            self._update_run_record(AgentWorkerStatus.RUNNING, last_event=f"model call {model_calls}", waiting_for="")
            await self._emit_progress("agent_model_started", {"model_call": model_calls, "model": self.model})
            async with asyncio.timeout(max(1, self.run_config.subagent_model_timeout_seconds)):
                response = await self.provider.complete(
                    messages=self.context.build_messages(),
                    tools=[] if finalization else self._schemas(),
                    model=self.model,
                )
            self.usage.merge(response.usage)
            assistant_message = {"role": "assistant", "content": response.content}
            if response.tool_calls:
                assistant_message["tool_calls"] = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
                    }
                    for call in response.tool_calls
                ]
            self.session.append_message(assistant_message)
            if response.content:
                await self._emit_progress(
                    "agent_assistant_message",
                    {
                        "content": response.content,
                        "model_call": model_calls,
                        "has_tool_calls": bool(response.tool_calls),
                        "usage": self.usage.to_dict(),
                    },
                )
            if finalization:
                final_text = response.content or self._budget_summary(finalization, model_calls=model_calls)
                final_status = "partial"
                break
            if not response.tool_calls:
                if self._queued_user_messages:
                    self._queued_user_messages = 0
                    if self.parent_session is not None:
                        self.parent_session.update_agent_record(self.sub_run_id, pending_messages=[])
                    continue
                if self.profile.name == "research" and self._research_failures and not self._research_recovery_used and self._has_turn_remaining(model_calls, reserve_final=True):
                    self._research_recovery_used = True
                    self.session.append_message(
                        {
                            "role": "user",
                            "content": (
                                "A web source failed during this research task. Before finalizing, check the evidence gap, "
                                "use the successful search snippets or an alternative public source, and return a partial "
                                "handoff only if the gap cannot be recovered."
                            ),
                            "metadata": {"synthetic": True, "source": "research_recovery"},
                        }
                    )
                    continue
                final_text = response.content
                break
            for tool_call in response.tool_calls:
                if self.max_tool_steps is not None and self.tool_steps >= self.max_tool_steps:
                    self._request_finalization("max_tool_steps")
                    final_status = "partial"
                    break
                if self._tool_failures.should_block(tool_call.name, tool_call.arguments):
                    self._request_finalization("no_progress")
                    final_status = "partial"
                    break
                result = await self._execute_tool_call(tool_call)
                self.tool_steps += 1
                _merge_web_summary_usage(self.usage, result)
                self._merge_tool_metadata(result)
                self._tool_failures.record(
                    tool_call.name,
                    tool_call.arguments,
                    failed=result.status in {ToolStatus.ERROR, ToolStatus.DENIED, ToolStatus.CANCELLED},
                )
                self.session.append_message(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": tool_call.name,
                        "content": result.to_model_content(),
                        "metadata": result.metadata,
                    }
                )
                # Tool-level denial/error is part of the child context. Let
                # the model recover with an alternative tool or source. A
                # profile/tool allowlist violation is unrecoverable, however,
                # and remains a blocked child task.
                if result.metadata.get("error_type") == "agent_tool_not_allowed":
                    final_text = result.content
                    final_status = "blocked"
                    break
                if self.max_tool_steps is not None and self.tool_steps >= self.max_tool_steps:
                    self._request_finalization("max_tool_steps")
                    final_status = "partial"
                    break
            if final_text:
                break
        if not final_text:
            final_text = self._budget_summary(self._forced_finalization_reason or "no_final_response", model_calls=model_calls)
            final_status = "partial"
        final_text = final_text.strip()
        if final_status == "blocked" and not self.open_questions:
            self.open_questions.append(final_text[:300])
        self._record_open_question_from_text(final_text)
        return SubagentResult(
            summary=final_text,
            agent=self.profile.name,
            sub_run_id=self.sub_run_id,
            model_calls=model_calls,
            tool_steps=self.tool_steps,
            files_read=self.files_read,
            files_modified=self.files_modified,
            risks=self.risks,
            open_questions=self.open_questions,
            status=final_status,
            termination_reason=self._forced_finalization_reason,
        )

    def _has_turn_remaining(self, model_calls: int, *, reserve_final: bool = False) -> bool:
        if self.max_turns is None:
            return True
        limit = self.max_turns - 1 if reserve_final else self.max_turns
        return model_calls < max(0, limit)

    def _request_finalization(self, reason: str) -> None:
        if self._forced_finalization_reason:
            return
        self._forced_finalization_reason = reason
        self.session.append_message(
            {
                "role": "user",
                "content": (
                    "Stop using tools and return the structured handoff now. Preserve the evidence already collected, "
                    "state every material evidence gap, and use status=partial unless progress is impossible without a "
                    "specific parent or user action."
                ),
                "metadata": {"synthetic": True, "source": "subagent_finalization", "reason": reason},
            }
        )

    def _finalize_metrics(self, result: SubagentResult) -> None:
        result.usage = self.usage
        if self._started_at > 0:
            result.duration_ms = max(0, round((monotonic() - self._started_at) * 1000))

    def _budget_summary(self, reason: str, *, model_calls: int) -> str:
        lines = [
            "## Subagent Budget Reached",
            f"- reason: {reason}",
            f"- agent: {self.profile.name}",
            f"- model_calls: {model_calls}/{self.max_turns if self.max_turns is not None else 'unbounded'}",
            f"- tool_steps: {self.tool_steps}/{self.max_tool_steps if self.max_tool_steps is not None else 'unbounded'}",
        ]
        if self.files_read:
            lines.append("- files_read: " + ", ".join(self.files_read[-10:]))
        if self.files_modified:
            lines.append("- files_modified: " + ", ".join(self.files_modified[-10:]))
        if self.risks:
            lines.append("- recent_risks: " + " | ".join(self.risks[-3:]))
        lines.append("- next_action: Parent agent should use the returned evidence, address the stated gap, or resume this subagent with more specific guidance.")
        return "\n".join(lines)

    async def _execute_tool_call(self, tool_call: ToolCall) -> ToolResult:
        tool = self.registry.get(tool_call.name)
        if tool is None or not self._tool_allowed(tool_call.name):
            result = ToolResult(
                ToolStatus.DENIED,
                (
                    f"Agent {self.profile.name} cannot use tool: {tool_call.name}.\n\n"
                    "This profile does not expose that tool. Return a blocked result to the parent agent instead of retrying a disallowed, nested, or unsafe operation."
                ),
                {
                    "error_type": "agent_tool_not_allowed",
                    "agent_blocked": True,
                    "requested_tool": tool_call.name,
                    "requested_arguments": tool_call.arguments,
                },
            )
            await self._emit_progress(
                "agent_tool_finished",
                {
                    "tool_call_id": tool_call.id,
                    "name": tool_call.name,
                    "arguments": tool_call.arguments,
                    "status": result.status.value,
                    "result": result.content,
                    "metadata": result.metadata,
                },
            )
            return result
        executor = ToolExecutor(
            cwd=self.cwd,
            registry=self.registry,
            session=self.parent_session or self.session,
            permission_mode=self.permission_mode,
            approve=self.approve,
            run_config=self.run_config,
            emit_progress=_noop_progress,
            is_cancelled=lambda: False,
            request_user_input=self.request_user_input,
            review_plan=self.review_plan,
            provider=self.provider,
            model=self.model,
            sandbox=self.sandbox,
            artifact_session=self.session,
            mcp_lock=self.mcp_lock,
        )
        step, decision, outcome = executor.plan(self.sub_run_id, tool_call)
        base_payload = {
            "tool_call_id": tool_call.id,
            "name": tool_call.name,
            "arguments": tool_call.arguments,
            "decision": decision.value,
            "metadata": step.metadata,
        }
        await self._emit_progress("agent_tool_requested", base_payload)
        if decision == PermissionDecision.ASK:
            context = permission_context_from_run_config(self.run_config, mode=self.permission_mode)
            if self.permission_mode == PermissionMode.AUTO:
                review, audit = await executor.auto_review(tool_call, outcome)
                if audit is not None:
                    base_payload["metadata"].update(
                        {
                            "auto_classifier_action": audit.action.value,
                            "auto_classifier_reason": audit.reason,
                            "auto_classifier_model": audit.model,
                            "auto_classifier_duration_ms": audit.duration_ms,
                            "auto_classifier_fallback": audit.fallback,
                        }
                    )
                if review.action == AutoReviewAction.APPROVE:
                    decision = PermissionDecision.ALLOW
                elif review.action == AutoReviewAction.REJECT_WITH_GUIDANCE:
                    result = ToolResult(
                        ToolStatus.DENIED,
                        f"Auto review blocked {tool_call.name}: {review.reason}",
                        {"error_type": "auto_review_guidance", "agent_blocked": True, **outcome.metadata_dict()},
                    )
                    await self._emit_progress("agent_tool_finished", {**base_payload, "status": result.status.value, "result": result.content, "metadata": result.metadata})
                    return result
            if decision == PermissionDecision.ASK:
                self._update_run_record(AgentWorkerStatus.WAITING_PERMISSION, last_event=f"waiting for parent approval: {tool_call.name}", waiting_for=tool_call.name)
                await self._emit_progress("agent_permission_requested", base_payload)
                approval_call = ToolCall(
                    id=tool_call.id,
                    name=tool_call.name,
                    arguments={
                        **tool_call.arguments,
                        "_agentlab_subagent": {"agent_id": self.sub_run_id, "agent_name": self.profile.name, "isolation": self.profile.isolation.value},
                        "_agentlab_permission": dict(step.metadata),
                    },
                )
                approval = await self.approve(approval_call, decision)
                executor.remember_approval(tool_call, approval)
                await self._emit_progress(
                    "agent_permission_resolved",
                    {
                        **base_payload,
                        "approved": approval.approved,
                        "action": approval.action.value,
                        "feedback": approval.feedback,
                    },
                )
                self._update_run_record(AgentWorkerStatus.RUNNING, last_event=f"permission resolved: {tool_call.name}", waiting_for="")
                if not approval.approved:
                    result = ToolResult(
                        ToolStatus.DENIED,
                        f"Parent denied {tool_call.name} for subagent {self.profile.name}.",
                        {"error_type": "parent_permission_denied", "agent_blocked": True, "subagent_blocked": True, **outcome.metadata_dict()},
                    )
                    await self._emit_progress("agent_tool_finished", {**base_payload, "status": result.status.value, "result": result.content, "metadata": result.metadata})
                    return result
                decision = PermissionDecision.ALLOW
                base_payload["decision"] = decision.value
        if decision == PermissionDecision.DENY:
            content = "\n\n".join(
                part
                for part in (
                    f"Permission blocked {tool_call.name}: {outcome.reason}",
                    f"Agent instruction: {outcome.agent_instruction}" if outcome.agent_instruction else "",
                    f"Safer alternative: {outcome.safer_alternative}" if outcome.safer_alternative else "",
                )
                if part
            )
            result = ToolResult(ToolStatus.DENIED, content, {"error_type": outcome.action.value, **outcome.metadata_dict()})
            await self._emit_progress("agent_tool_finished", {**base_payload, "status": result.status.value, "result": result.content, "metadata": result.metadata})
            return result
        planned = [PlannedToolCall(step=step, tool_call=tool_call, decision=decision, outcome=outcome)]
        self._update_run_record(AgentWorkerStatus.RUNNING, last_event=f"running tool: {tool_call.name}", waiting_for="")
        await self._emit_progress("agent_tool_started", base_payload)
        if tool_call.name == "mcp_call_tool" or str(tool_call.name).startswith("mcp__"):
            outcomes = await executor.execute_many(planned)
        else:
            try:
                async with asyncio.timeout(max(1, self.run_config.subagent_tool_timeout_seconds)):
                    outcomes = await executor.execute_many(planned)
            except asyncio.TimeoutError:
                result = ToolResult(
                    ToolStatus.ERROR,
                    f"Agent tool call timed out after {self.run_config.subagent_tool_timeout_seconds} seconds: {tool_call.name}",
                    {"error_type": "tool_timeout", "tool": tool_call.name},
                )
                await self._emit_progress("agent_tool_finished", {**base_payload, "status": result.status.value, "result": result.content, "metadata": result.metadata})
                return result
        result = outcomes[0][1]
        await self._emit_progress(
            "agent_tool_finished",
            {
                **base_payload,
                "status": result.status.value,
                "result": result.content,
                "metadata": result.metadata,
                "duration_ms": outcomes[0][0].duration_ms,
                "checkpoint_id": outcomes[0][0].checkpoint_id,
                "error_type": outcomes[0][0].error_type,
            },
        )
        return result
    async def _finalize_sandbox(self, result: SubagentResult) -> SubagentResult:
        if not self.sandbox.active:
            return result
        if not self._owns_sandbox:
            return result
        diff = await self.sandbox.diff()
        if diff is None or not diff.changed_files:
            await self.sandbox.discard()
            return result
        # Child worktrees are candidates, never a direct path into the parent's
        # workspace. Keep the worktree available for a parent review/apply step.
        candidate = {
            "schema_version": 1,
            "agent_id": self.sub_run_id,
            "agent_name": self.profile.name,
            "sandbox_id": diff.sandbox_id,
            "sandbox_path": diff.sandbox_path,
            "changed_files": diff.changed_files,
            "binary_files": diff.binary_files,
            "diff": diff.diff,
            "diff_review": diff.review.to_payload() if diff.review else {},
        }
        candidate_path = self.session.session_dir / CANDIDATE_FILE
        candidate_path.write_text(json.dumps(candidate, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        self.sandbox_candidate_ref = self._subagent_relative_path(CANDIDATE_FILE)
        result.sandbox_candidate_ref = self.sandbox_candidate_ref
        result.files_modified.extend(file for file in diff.changed_files if file not in result.files_modified)
        result.risks.append("Subagent changes are pending parent review and have not been applied to the workspace.")
        return result

    def _schemas(self) -> list[dict[str, Any]]:
        schemas = []
        for schema in self.registry.schemas(self.permission_mode, run_config=self.run_config):
            name = str(schema.get("function", {}).get("name", ""))
            if self._tool_allowed(name):
                schemas.append(schema)
        return schemas

    def _effective_allowed_tools(self, base: set[str]) -> set[str]:
        if self.allow_plan_safe_mcp and self.mcp_manager is not None:
            return base | READ_ONLY_MCP_TOOLS
        return base

    def _tool_allowed(self, name: str) -> bool:
        if "*" in self.allowed_tools or name in self.allowed_tools:
            return True
        allowed_direct_mcp = {tool for tool in self.allowed_tools if tool.startswith("mcp__")}
        if allowed_direct_mcp and name.startswith("mcp__"):
            return name in allowed_direct_mcp
        if not (self.allow_plan_safe_mcp and self.mcp_manager is not None and name.startswith("mcp__")):
            return False
        lookup = getattr(self.mcp_manager, "cached_tool_by_direct_name", None)
        tool_info = lookup(name) if lookup is not None else None
        if tool_info is None:
            return False
        return bool(getattr(tool_info, "plan_safe", False) and not getattr(tool_info, "destructive", False))

    def _fallback_result(self, task: str, focus: str) -> SubagentResult:
        files_read = self._discover_files()
        if self.max_tool_steps is not None:
            files_read = files_read[: self.max_tool_steps]
        summary = self._summarize(task, focus, files_read)
        return SubagentResult(
            summary=summary,
            agent=self.profile.name,
            sub_run_id=self.sub_run_id,
            model_calls=1,
            tool_steps=len(files_read),
            files_read=files_read,
        )

    async def _record_finished(self, result: SubagentResult) -> None:
        if result.status in {"ok", "partial"}:
            await self._record_parent_task_result(result)
        elif result.status == "error":
            await self._record_parent_task_result(result, forced_status=TaskStatus.PENDING)
        elif result.status in {"blocked", "paused"}:
            await self._record_parent_task_result(result, forced_status=TaskStatus.PENDING)
        if self.parent_session is None or not self.record_lifecycle_events:
            self._update_run_record(
                _result_run_status(result),
                last_event=_result_last_event(result),
                waiting_for="",
                handoff_ref=result.handoff.result_ref if result.handoff else "",
                error=result.summary if result.status in {"error", "blocked", "paused"} else "",
                duration_ms=result.duration_ms,
            )
            return
        event_name = {
            "error": "agent_failed",
            "blocked": "agent_blocked",
            "paused": "agent_paused",
        }.get(result.status, "agent_finished")
        self.parent_session.append_runtime_event(_runtime_event(event_name, self.sub_run_id, result.to_metadata()))
        self._update_run_record(
            _result_run_status(result),
            last_event=_result_last_event(result),
            waiting_for="",
            handoff_ref=result.handoff.result_ref if result.handoff else "",
            error=result.summary if result.status in {"error", "blocked", "paused"} else "",
            duration_ms=result.duration_ms,
        )

    async def _update_parent_task(self, status: str) -> None:
        if self.parent_session is None or not self.task_id:
            return
        existing = self.parent_session.get_task(self.task_id)
        if existing is None:
            return
        owner = self._task_owner()
        payload = {
            **existing.to_dict(),
            "status": status,
            "owner": owner,
            "active_form": existing.active_form or existing.subject,
            "updated_at": now_iso(),
            "run_id": existing.run_id or self.sub_run_id,
        }
        self.parent_session.append_task_event(payload)
        await self._emit_progress("agent_task_updated", {"task": payload, "task_id": self.task_id})

    async def _record_parent_task_result(self, result: SubagentResult, forced_status: TaskStatus | None = None) -> None:
        if self.parent_session is None or not self.task_id:
            return
        existing = self.parent_session.get_task(self.task_id)
        if existing is None:
            return
        owner = self._task_owner()
        status = forced_status or TaskStatus.IN_PROGRESS
        evidence_summary = result.summary
        handoff_ref = result.handoff.result_ref if result.handoff is not None else ""
        evidence = TaskEvidence(
            type="agent",
            summary=evidence_summary,
            path=handoff_ref,
            tool_call_id=self.sub_run_id,
            status=result.status,
            created_at=now_iso(),
        )
        payload = {
            **existing.to_dict(),
            "status": status.value,
            "owner": owner,
            "evidence": [item.to_dict() for item in [*existing.evidence, evidence]],
            "blocker_reason": (result.termination_reason or result.summary[:300]) if result.status in {"blocked", "error", "paused"} else existing.blocker_reason,
            "next_action": (
                "Resume the subagent or address the recorded blocker before continuing the task."
                if result.status in {"blocked", "error", "paused"}
                else ("Use the returned evidence and resolve any open questions in the parent task." if result.open_questions else existing.next_action)
            ),
            "updated_at": now_iso(),
            "run_id": existing.run_id or self.sub_run_id,
        }
        self.parent_session.append_task_event(payload)
        await self._emit_progress("agent_task_updated", {"task": payload, "task_id": self.task_id})

    async def _emit_progress(self, event: str, payload: dict[str, Any]) -> None:
        self._event_sequence += 1
        if self.parent_session is not None:
            record = self.parent_session.get_agent(self.sub_run_id)
            if record is not None:
                activity = str(payload.get("last_event") or payload.get("name") or event)
                recent = [*record.recent_activities, activity][-5:]
                self.parent_session.update_agent_record(
                    self.sub_run_id,
                    event_sequence=self._event_sequence,
                    last_activity=activity,
                    recent_activities=recent,
                )
        await self.emit_progress(
            {
                "event": event,
                "sequence": self._event_sequence,
                "agent": self.profile.name,
                "agent_name": self.profile.name,
                "sub_run_id": self.sub_run_id,
                "agent_id": self.sub_run_id,
                "task_id": self.task_id,
                **payload,
            }
        )

    def _upsert_run_record(self, status: AgentWorkerStatus, *, task: str = "", focus: str = "", last_event: str = "", waiting_for: str = "", handoff_ref: str = "") -> None:
        if self.parent_session is None:
            return
        now = now_iso()
        self.parent_session.upsert_agent_record(
            AgentRunRecord(
                agent_id=self.sub_run_id,
                agent_name=self.profile.name,
                task=task or self.delegated_task,
                description=focus or self.focus,
                task_id=self.task_id,
                parent_run_id=self.parent_run_id,
                parent_tool_call_id=self.parent_tool_call_id,
                parent_agent_id=self.previous_sub_run_id,
                depth=0,
                status=status,
                mode=self.run_mode,
                permission_mode=self.permission_mode.value,
                isolation=self.profile.isolation,
                transcript_ref=self._subagent_relative_path("transcript.jsonl"),
                result_ref=handoff_ref or self._subagent_relative_path(RESULT_FILE),
                last_event=last_event,
                waiting_for=waiting_for,
                started_at=now,
                updated_at=now,
            )
        )

    def _update_run_record(self, status: AgentWorkerStatus, *, last_event: str = "", waiting_for: str = "", handoff_ref: str = "", error: str = "", duration_ms: int = 0) -> None:
        if self.parent_session is None:
            return
        self.parent_session.update_agent_record(
            self.sub_run_id,
            status=status.value,
            last_event=last_event,
            last_activity=last_event,
            waiting_for=waiting_for,
            result_ref=handoff_ref,
            error=error,
            input_tokens=self.usage.input_tokens,
            output_tokens=self.usage.output_tokens,
            tool_steps=self.tool_steps,
            model_calls=self._model_calls,
            duration_ms=duration_ms,
        )

    def _task_owner(self) -> str:
        if self.task_owner:
            return self.task_owner
        return f"{self.task_owner_prefix}:{self.profile.name}:{self.sub_run_id}"

    def _merge_tool_metadata(self, result: ToolResult) -> None:
        self.files_read.extend(path for path in result.files_read if path not in self.files_read)
        self.files_modified.extend(path for path in result.files_modified if path not in self.files_modified)
        if result.status in {ToolStatus.ERROR, ToolStatus.DENIED, ToolStatus.CANCELLED}:
            self.risks.append(result.content[:300])
        if result.metadata.get("web"):
            for attempt in result.metadata.get("provider_attempts") or []:
                if isinstance(attempt, dict) and attempt not in self._provider_attempts:
                    self._provider_attempts.append(dict(attempt))
            sources = result.metadata.get("sources") or []
            for source in sources:
                if isinstance(source, dict):
                    url = str(source.get("url") or "")
                    if url and url not in self._research_sources:
                        self._research_sources.append(url)
            if result.status in {ToolStatus.ERROR, ToolStatus.DENIED}:
                url = str(result.metadata.get("url") or result.metadata.get("host") or result.metadata.get("provider") or "")
                if url and url not in self._research_failures:
                    self._research_failures.append(url)
        self._record_open_question_from_text(result.content)

    def _record_open_question_from_text(self, content: str) -> None:
        text = content.lower()
        if "open question" in text or "needs input" in text:
            self.open_questions.append(content[:300])

    def _finalize_handoff_result(self, result: SubagentResult) -> SubagentResult:
        handoff = self._build_handoff(result)
        result_ref = self._write_handoff(handoff)
        handoff.result_ref = result_ref
        handoff.handoff_ref = result_ref
        result.handoff = handoff
        result.summary = self._render_compact_handoff(handoff)
        result.files_read = list(handoff.files_read)
        result.files_modified = list(handoff.files_modified)
        result.risks = list(handoff.risks)
        result.open_questions = list(handoff.open_questions)
        result.status = handoff.status or result.status
        self.session.append_context_summary(
            {
                "source": "agent",
                "agent": self.profile.name,
                "agent_name": self.profile.name,
                "summary": result.summary,
                "result_ref": handoff.result_ref,
                "handoff_ref": handoff.handoff_ref,
                "transcript_ref": handoff.transcript_ref,
                "files_read": result.files_read,
                "files_modified": result.files_modified,
                "model_calls": result.model_calls,
                "tool_steps": result.tool_steps,
            }
        )
        return result

    def _build_handoff(self, result: SubagentResult) -> SubagentHandoff:
        parsed = self._parse_handoff_json(result.summary)
        status = _handoff_status(str(parsed.get("status") or result.status or "ok"))
        if result.termination_reason or result.status in {"blocked", "error", "paused"}:
            status = result.status
        headline = _clean_text(str(parsed.get("headline") or ""))
        findings = _clean_list(parsed.get("findings"))
        evidence_refs = _clean_list(parsed.get("evidence_refs") or parsed.get("evidenceRefs"))
        files_read = _dedupe([*_clean_list(parsed.get("files_read") or parsed.get("filesRead")), *result.files_read])
        files_modified = _dedupe([*_clean_list(parsed.get("files_modified") or parsed.get("filesModified")), *result.files_modified])
        commands_run = _clean_list(parsed.get("commands_run") or parsed.get("commandsRun"))
        risks = _dedupe([*_clean_list(parsed.get("risks")), *result.risks])
        open_questions = _dedupe([*_clean_list(parsed.get("open_questions") or parsed.get("openQuestions")), *result.open_questions])
        attempts = _dedupe(_clean_list(parsed.get("attempts")))
        failed_sources = _dedupe([*_clean_list(parsed.get("failed_sources") or parsed.get("failedSources")), *self._research_failures])
        attempts.extend(item for item in self._research_sources if item not in attempts)
        recommended_next_action = _clean_text(str(parsed.get("recommended_next_action") or parsed.get("recommendedNextAction") or ""))
        if not headline:
            headline = _first_meaningful_line(result.summary) or f"Subagent {self.profile.name} finished with status {status}."
        if not findings and result.summary:
            findings = [_clean_text(result.summary)]
        if files_read:
            evidence_refs.extend(f"file:{path}" for path in files_read if f"file:{path}" not in evidence_refs)
        if files_modified:
            evidence_refs.extend(f"modified:{path}" for path in files_modified if f"modified:{path}" not in evidence_refs)
        if result.sandbox_candidate_ref and result.sandbox_candidate_ref not in evidence_refs:
            evidence_refs.append(result.sandbox_candidate_ref)
            if not recommended_next_action:
                recommended_next_action = "Review the isolated sandbox candidate in the parent session before applying it."
        if status == "blocked" and not open_questions:
            open_questions = [headline]
        if status == "ok" and failed_sources:
            status = "partial"
        transcript_ref = self._subagent_relative_path("transcript.jsonl")
        return SubagentHandoff(
            status=status,
            headline=_limit_text(headline),
            findings=[_limit_text(item) for item in findings if item],
            evidence_refs=_dedupe(evidence_refs),
            files_read=files_read,
            files_modified=files_modified,
            commands_run=[_limit_text(item) for item in commands_run if item],
            risks=[_limit_text(item) for item in risks if item],
            open_questions=[_limit_text(item) for item in open_questions if item],
            recommended_next_action=_limit_text(recommended_next_action),
            transcript_ref=transcript_ref,
            sub_run_id=self.sub_run_id,
            agent_id=self.sub_run_id,
            agent=self.profile.name,
            agent_name=self.profile.name,
            usage=result.usage.to_dict(),
            duration_ms=result.duration_ms,
            attempts=attempts,
            failed_sources=failed_sources,
            provider_attempts=list(self._provider_attempts),
            termination_reason=result.termination_reason or _clean_text(str(parsed.get("termination_reason") or parsed.get("terminationReason") or "")),
        )

    def _parse_handoff_json(self, text: str) -> dict[str, Any]:
        raw = text.strip()
        if not raw:
            return {}
        candidates = [raw]
        if "```" in raw:
            parts = raw.split("```")
            candidates.extend(part.removeprefix("json").strip() for part in parts if part.strip())
        start = raw.find("{")
        end = raw.rfind("}")
        if start >= 0 and end > start:
            candidates.append(raw[start : end + 1])
        for candidate in candidates:
            try:
                data = json.loads(candidate)
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict):
                return data
        return {}

    def _write_handoff(self, handoff: SubagentHandoff) -> str:
        path = self.session.session_dir / RESULT_FILE
        relative = self._subagent_relative_path(RESULT_FILE)
        payload = handoff.to_dict()
        payload["result_ref"] = relative
        payload["handoff_ref"] = relative
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        handoff.result_ref = relative
        handoff.handoff_ref = relative
        return relative

    def _subagent_relative_path(self, filename: str) -> str:
        if self.parent_session is not None:
            return f"agents/{self.sub_run_id}/{filename}"
        return filename

    def _render_compact_handoff(self, handoff: SubagentHandoff) -> str:
        lines = [f"Subagent {handoff.agent or handoff.agent_name} {handoff.status}: {handoff.headline}"]
        for title, values, limit in [
            ("Findings", handoff.findings, COMPACT_FINDING_LIMIT),
            ("Evidence", handoff.evidence_refs, COMPACT_EVIDENCE_LIMIT),
            ("Risks", handoff.risks, COMPACT_RISK_LIMIT),
            ("Open questions", handoff.open_questions, COMPACT_OPEN_QUESTION_LIMIT),
        ]:
            items = [item for item in values if item][:limit]
            if not items:
                continue
            lines.append(f"{title}:")
            lines.extend(f"- {_limit_text(item)}" for item in items)
        if handoff.recommended_next_action:
            lines.append(f"Next: {handoff.recommended_next_action}")
        if handoff.result_ref or handoff.handoff_ref:
            lines.append(f"Result: {handoff.result_ref or handoff.handoff_ref}")
        if handoff.transcript_ref:
            lines.append(f"Transcript: {handoff.transcript_ref}")
        return "\n".join(lines)

    def _discover_files(self) -> list[str]:
        files: list[str] = []
        for path in sorted(self.cwd.rglob("*")):
            if path.is_file() and ".agentlab" not in path.parts:
                files.append(str(path.relative_to(self.cwd)))
        return files

    def _task_prompt(self, task: str, focus: str) -> str:
        lines = [
            f"Delegated task: {task}",
            f"Subagent: {self.profile.name}",
        ]
        if focus:
            lines.append(f"Focus: {focus}")
        lines.append("Return only findings or work product that help the parent agent continue.")
        lines.append(HANDOFF_INSTRUCTIONS)
        return "\n".join(lines)

    def _summarize(self, task: str, focus: str, files_read: list[str]) -> str:
        lines = [f"{self.profile.name} task: {task}"]
        if focus:
            lines.append(f"focus: {focus}")
        if files_read:
            lines.append("files:")
            lines.extend(f"- {path}" for path in files_read[:12])
        return "\n".join(lines)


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


class ExploreSubagent:
    """Compatibility wrapper for the original read-only explore subagent."""

    def __init__(
        self,
        cwd: Path,
        *,
        provider: LLMProvider | None = None,
        model: str = "",
        parent_session: SessionStore | None = None,
        run_config: AgentRunConfig | None = None,
        max_turns: int | None = None,
        max_tool_steps: int | None = None,
        owner: str | None = None,
        task_id: str = "",
    ) -> None:
        self.cwd = cwd.resolve()
        self.provider = provider
        self.model = model
        self.parent_session = parent_session
        self.run_config = run_config
        self.max_turns = max_turns
        self.max_tool_steps = max_tool_steps
        self.owner = owner or f"explore:{uuid4().hex[:8]}"
        self.task_id = task_id

    async def run(self, task: str, focus: str = "") -> SubagentResult:
        profile = _builtin_profiles()["explore"]
        runner = SubagentRunner(
            self.cwd,
            profile=profile,
            provider=self.provider,
            model=self.model,
            parent_session=self.parent_session,
            run_config=self.run_config,
            max_turns=self.max_turns,
            max_tool_steps=self.max_tool_steps,
            sub_run_id=self.owner,
            task_id=self.task_id,
        )
        return await runner.run(task, focus)


async def _deny_approval(_: ToolCall, __: PermissionDecision) -> ApprovalDecision:
    return ApprovalDecision(approved=False, remember="none")


async def _noop_user_input(_: dict[str, Any]) -> dict[str, Any]:
    return {"answer": ""}


async def _noop_plan_review(_: dict[str, Any]) -> dict[str, Any]:
    return {"decision": "cancel", "feedback": ""}


async def _noop_progress(_: Any, __: dict[str, Any]) -> None:
    return None


def _builtin_profiles() -> dict[str, SubagentProfile]:
    return {
        "explore": SubagentProfile(
            name="explore",
            description="Read-only codebase research and summarization.",
            system_prompt=EXPLORE_PROMPT,
            tools=set(WORKSPACE_READ_TOOLS),
            permission_mode=PermissionMode.PLAN,
        ),
        "research": SubagentProfile(
            name="research",
            description="Read-only external web research with sources.",
            system_prompt=RESEARCH_PROMPT,
            tools=set(RESEARCH_TOOLS),
            permission_mode=PermissionMode.PLAN,
        ),
        "plan": SubagentProfile(
            name="plan",
            description="Read-only planning and clarification subagent.",
            system_prompt=PLAN_PROMPT,
            tools=set(PLAN_TOOLS),
            permission_mode=PermissionMode.PLAN,
        ),
        "general-purpose": SubagentProfile(
            name="general-purpose",
            description="Independent-context agent for complex research, multi-step operations, and isolated code changes.",
            system_prompt=GENERAL_PURPOSE_PROMPT,
            tools=set(GENERAL_PURPOSE_TOOLS),
            permission_mode=PermissionMode.AUTO,
            isolation=AgentIsolation.WORKTREE,
        ),
    }


def _load_custom_profile(path: Path) -> SubagentProfile:
    text = path.read_text(encoding="utf-8")
    frontmatter, body = _split_frontmatter(text)
    config = CustomAgentConfig.model_validate(_parse_frontmatter(frontmatter))
    tools = set(config.tools if isinstance(config.tools, list) else [])
    if not tools:
        tools = {"*"}
    known_tools = WORKSPACE_READ_TOOLS | RESEARCH_TOOLS | {"edit_file", "apply_patch", "write_file", "run_shell", "task_create", "task_update", "ask_user_question", "propose_plan", "*"}
    unknown = tools - known_tools
    if unknown:
        raise ValueError(f"unknown tools: {', '.join(sorted(unknown))}")
    prompt = body.strip() or f"You are AgentLab subagent {config.name}. Complete the delegated task and return a concise summary."
    return SubagentProfile(
        name=config.name,
        description=config.description,
        system_prompt=prompt,
        tools=tools,
        permission_mode=config.permission_mode,
        model=config.model,
        max_turns=config.max_turns,
        max_tool_steps=config.max_tool_steps,
        source=str(path),
    )


def _split_frontmatter(text: str) -> tuple[str, str]:
    if not text.startswith("---\n"):
        raise ValueError("missing YAML frontmatter")
    end = text.find("\n---", 4)
    if end < 0:
        raise ValueError("unterminated YAML frontmatter")
    frontmatter = text[4:end]
    body = text[end + 4 :]
    return frontmatter, body.strip()


def _parse_frontmatter(text: str) -> dict[str, Any]:
    data: dict[str, Any] = {}
    current_key = ""
    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if line.startswith("  - ") and current_key:
            data.setdefault(current_key, []).append(_strip_scalar(line[4:]))
            continue
        if ":" not in line:
            raise ValueError(f"invalid frontmatter line: {line}")
        key, value = line.split(":", 1)
        current_key = _normalize_key(key.strip())
        value = value.strip()
        if value == "":
            data[current_key] = []
            continue
        data[current_key] = _parse_scalar_or_list(value)
    return data


def _clean_text(value: str) -> str:
    return " ".join(str(value or "").split()).strip()


def _limit_text(value: str, limit: int = COMPACT_ITEM_CHAR_LIMIT) -> str:
    text = _clean_text(value)
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "…"


def _clean_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [_clean_text(value)] if _clean_text(value) else []
    if not isinstance(value, list):
        return [_clean_text(str(value))] if _clean_text(str(value)) else []
    items: list[str] = []
    for item in value:
        if isinstance(item, dict):
            text = item.get("summary") or item.get("path") or item.get("command") or json.dumps(item, ensure_ascii=False)
        else:
            text = str(item)
        cleaned = _clean_text(text)
        if cleaned:
            items.append(cleaned)
    return items


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        item = _clean_text(value)
        if not item or item in seen:
            continue
        seen.add(item)
        result.append(item)
    return result


def _first_meaningful_line(text: str) -> str:
    for line in str(text or "").splitlines():
        cleaned = _clean_text(line)
        if cleaned and not cleaned.startswith("{") and not cleaned.startswith("}"):
            return cleaned
    return _clean_text(text)


def _handoff_status(value: str) -> str:
    normalized = _clean_text(value).lower()
    if normalized in {"ok", "partial", "blocked", "error", "paused"}:
        return normalized
    if normalized in {"failed", "failure"}:
        return "error"
    return "ok"


def _normalize_key(key: str) -> str:
    if key == "permissionMode":
        return "permission_mode"
    if key == "maxTurns":
        return "max_turns"
    if key == "maxToolSteps":
        return "max_tool_steps"
    return key


def _parse_scalar_or_list(value: str) -> Any:
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        if not inner:
            return []
        return [_strip_scalar(item) for item in inner.split(",")]
    return _strip_scalar(value)


def _strip_scalar(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def _runtime_event(event: str, run_id: str, payload: dict[str, Any]):
    from agentlab.core.models import AgentEvent

    return AgentEvent(event=event, run_id=run_id, payload=payload)


def _result_run_status(result: SubagentResult) -> AgentWorkerStatus:
    if result.status == "error":
        return AgentWorkerStatus.FAILED
    if result.status == "paused":
        return AgentWorkerStatus.PAUSED
    if result.status == "blocked":
        return AgentWorkerStatus.BLOCKED
    return AgentWorkerStatus.COMPLETED


def _result_last_event(result: SubagentResult) -> str:
    if result.handoff is not None and result.handoff.headline:
        return result.handoff.headline
    first_line = next((line.strip() for line in result.summary.splitlines() if line.strip()), "")
    return first_line[:300] or f"finished with status {result.status}"

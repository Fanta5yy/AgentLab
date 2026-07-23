"""Context assembly and compaction helpers."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from agentlab.config import AUTO_COMPACT_THRESHOLD, MODEL_CONTEXT_WINDOW_TOKENS
from agentlab.core.models import AgentRunConfig, UsageInfo
from agentlab.session import SessionStore, estimate_tokens

DEFAULT_PROJECT_FILES = [
    "AGENTS.md",
    "CLAUDE.md",
    ".claude/settings.json",
]


@dataclass(slots=True)
class CompactedContext:
    messages: list[dict[str, Any]]
    summary: str = ""
    estimated_chars: int = 0
    estimated_tokens: int = 0
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ContextWindowStatus:
    active_tokens: int
    context_window_tokens: int
    remaining_tokens: int
    trigger_tokens: int
    target_tokens: int
    percent_used: float
    needs_compaction: bool

    def usage(self) -> UsageInfo:
        return UsageInfo(
            context_percent=self.percent_used,
            active_tokens=self.active_tokens,
            context_window_tokens=self.context_window_tokens,
            remaining_tokens=self.remaining_tokens,
            compact_trigger_tokens=self.trigger_tokens,
            compact_target_tokens=self.target_tokens,
        )


@dataclass(slots=True)
class ContextManager:
    cwd: Path
    session: SessionStore
    system_prompt: str
    project_files: list[str] = field(default_factory=lambda: list(DEFAULT_PROJECT_FILES))
    context_window_tokens: int = MODEL_CONTEXT_WINDOW_TOKENS
    auto_compact_threshold: float = AUTO_COMPACT_THRESHOLD
    run_config: AgentRunConfig = field(default_factory=AgentRunConfig)
    mcp_snapshot: Callable[[], str] | None = None
    permission_mode: str = "default"

    def build_messages(self, *, include_project_files: bool = True) -> list[dict[str, Any]]:
        self.session.sync_plan_files()
        messages = self._base_messages(include_project_files=include_project_files)
        compaction = self.session.latest_compaction()
        if compaction and compaction.summary:
            messages.append({"role": "system", "content": self._format_compaction_summary(compaction.summary)})
        active_messages = self.session.active_messages_after_compaction()
        messages.extend(self._prepare_active_messages(active_messages))
        return messages

    def needs_compaction(self) -> bool:
        if self.run_config.compaction_strategy == "off":
            return False
        return self.window_status(include_project_files=False).needs_compaction

    def has_compactable_messages(self) -> bool:
        """Return True when active history has messages that can move into summary."""

        messages = self.session.active_messages_after_compaction()
        if not messages:
            return False
        retained = self._retained_messages(messages)
        retained_ids = {str(item.get("id", "")) for item in retained}
        return any(str(message.get("id", "")) not in retained_ids for message in messages)

    def compact(
        self,
        focus: str = "",
        *,
        trigger_reason: str = "manual",
        phase: str = "standalone",
        summary_override: str | None = None,
        usage: UsageInfo | None = None,
    ) -> CompactedContext:
        messages = self.session.active_messages_after_compaction()
        retained = self._retained_messages(messages)
        source = [message for message in messages if str(message.get("id", "")) not in {str(item.get("id", "")) for item in retained}]
        previous = self.session.latest_compaction()
        recent_tail = self._serialize_messages(retained)
        if summary_override is not None:
            summary = summary_override.strip()
        else:
            summary = self._summarize(source, focus, previous_summary=previous.summary if previous else "")
        summary = self._fit_summary_to_budget(summary)
        cleared_tool_results = self._cleared_tool_result_ids(source)
        before_window = self.build_messages(include_project_files=True)
        before_tokens = self.estimate_tokens(before_window)
        payload = {
            "strategy": self._resolved_strategy(),
            "focus": focus,
            "summary": summary,
            "summary_markdown": summary,
            "recent_tail": recent_tail,
            "trigger_reason": trigger_reason,
            "phase": phase,
            "source_message_ids": [str(message.get("id", "")) for message in source if message.get("id")],
            "retained_message_ids": [str(message.get("id", "")) for message in retained if message.get("id")],
            "cleared_tool_results": cleared_tool_results,
            "before_chars": self.estimate_chars(before_window),
            "before_tokens": before_tokens,
            "active_tokens_before": before_tokens,
            "model_context_window_tokens": self.context_token_budget(),
            "target_tokens": self.compact_target_tokens(),
            "quality_warnings": [],
        }
        compacted = self._base_messages(include_project_files=True)
        if summary:
            compacted.append({"role": "system", "content": self._format_compaction_summary(summary)})
        compacted.extend(self._prepare_active_messages(retained))
        payload["after_chars"] = self.estimate_chars(compacted)
        payload["after_tokens"] = self.estimate_tokens(compacted)
        payload["active_tokens_after"] = payload["after_tokens"]
        if usage is not None:
            payload["compaction_usage"] = usage.to_dict()
        else:
            payload["compaction_usage"] = {}
        if payload["after_tokens"] > self.compact_target_tokens() + self.run_config.recent_tail_tokens:
            payload["quality_warnings"].append("compacted context is above target because retained/project context is large")
        if summary and estimate_tokens(summary) > self.compact_target_tokens():
            payload["quality_warnings"].append("summary is above compact target after truncation")
        return CompactedContext(
            messages=compacted,
            summary=summary,
            estimated_chars=payload["after_chars"],
            estimated_tokens=payload["after_tokens"],
            payload=payload,
        )

    def estimate_chars(self, messages: list[dict[str, Any]]) -> int:
        return sum(len(str(message.get("content", ""))) for message in messages)

    def estimate_tokens(self, messages: list[dict[str, Any]]) -> int:
        total = 0
        for message in messages:
            content = str(message.get("content", ""))
            # ``estimated_tokens`` is stored for transcript display, but tool
            # calls are transmitted outside content and must count here too.
            total += max(int(message.get("estimated_tokens") or 0), estimate_tokens(content))
            tool_calls = message.get("tool_calls")
            if tool_calls:
                total += estimate_tokens(json.dumps(tool_calls, ensure_ascii=False, sort_keys=True, default=str))
        return total

    def estimate_request_tokens(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> int:
        """Estimate the full provider payload, including function schemas."""

        return self.estimate_tokens(messages) + estimate_tokens(json.dumps(tools, ensure_ascii=False, sort_keys=True, default=str))

    def context_token_budget(self) -> int:
        if self.run_config.context_window_chars is not None:
            return max(1, self.run_config.context_window_chars // 4)
        return max(1, self.context_window_tokens or self.run_config.model_context_window_tokens)

    def compact_target_tokens(self) -> int:
        configured = int(self.run_config.compact_target_tokens or 0)
        if configured > 0:
            return max(16, min(configured, self.context_token_budget()))
        return max(16, int(self.context_token_budget() * self.run_config.compact_target_ratio))

    def recent_tail_token_budget(self) -> int:
        window_scaled = max(1, int(self.context_token_budget() * 0.25))
        return max(1, min(self.run_config.recent_tail_tokens, window_scaled))

    def window_status(
        self,
        *,
        messages: list[dict[str, Any]] | None = None,
        include_project_files: bool = True,
        extra_tokens: int = 0,
    ) -> ContextWindowStatus:
        current = messages if messages is not None else self.build_messages(include_project_files=include_project_files)
        active = self.estimate_tokens(current) + max(0, extra_tokens)
        window = self.context_token_budget()
        trigger_ratio = self.run_config.compact_trigger_ratio or self.auto_compact_threshold
        trigger = min(window, max(1, int(window * trigger_ratio)))
        target = self.compact_target_tokens()
        remaining = max(0, window - active)
        return ContextWindowStatus(
            active_tokens=active,
            context_window_tokens=window,
            remaining_tokens=remaining,
            trigger_tokens=trigger,
            target_tokens=target,
            percent_used=min(1.0, active / max(1, window)),
            needs_compaction=active >= trigger,
        )

    def _load_project_context(self) -> str:
        blocks: list[str] = []
        for rel in self.project_files:
            path = self.cwd / rel
            if path.exists() and path.is_file():
                blocks.append(f"[{rel}]\n{path.read_text(encoding='utf-8', errors='replace')}")
        return "\n\n".join(blocks)

    def _base_messages(self, *, include_project_files: bool) -> list[dict[str, Any]]:
        messages = [{"role": "system", "content": self.system_prompt}]
        if include_project_files:
            project_context = self._load_project_context()
            if project_context:
                messages.append({"role": "system", "content": project_context})
        agent_snapshot = self._format_agent_registry_snapshot()
        if agent_snapshot:
            messages.append({"role": "system", "content": agent_snapshot})
        messages.append({"role": "system", "content": self._format_permission_policy_snapshot()})
        task_snapshot = self._format_task_snapshot()
        if task_snapshot:
            messages.append({"role": "system", "content": task_snapshot})
        background_agents = self._format_background_agent_snapshot()
        if background_agents:
            messages.append({"role": "system", "content": background_agents})
        plan_snapshot = self._format_plan_snapshot()
        if plan_snapshot:
            messages.append({"role": "system", "content": plan_snapshot})
        mcp_snapshot = self.mcp_snapshot() if self.mcp_snapshot is not None else ""
        if mcp_snapshot:
            messages.append({"role": "system", "content": mcp_snapshot})
        return messages

    def _format_permission_policy_snapshot(self) -> str:
        mode = self.permission_mode
        lines = [
            "Permission Policy Snapshot:",
            f"- Current mode: {mode}",
            "- User permission rules use Claude-style Tool(specifier): Read(path), Edit(path), Bash(command-prefix), mcp__server, mcp__server__*, mcp__server__tool, and Agent(name). Internal capabilities are implementation details.",
            "- Session artifacts are not workspace files. Use read_artifact with exact artifact_ref/result_ref/transcript_ref values returned by tools; do not use read_file for tool-results or agents/<id>/result.json.",
            "- default: read-only tools run directly; workspace edits, session mutation, write/unknown shell, network shell, and external-side-effect MCP tools require review.",
            "- acceptEdits: normal workspace file edits and simple in-workspace filesystem shell edits can run; protected paths, installs, migrations, network, and external side effects still require review.",
            f"- plan: read-only workspace exploration, read-only shell, plan tools, plan-safe MCP tools, and edits only to the current session's plans/*.md artifacts are allowed; ordinary workspace edits, session mutation, and external side effects are blocked. To edit a plan artifact, use workspace_file paths under .agentlab/sessions/{self.session.session_id}/plans/.",
            "- auto: read-only and normal workspace edits run; shell write/format commands use the local reviewer plus sandbox; installs, migrations, network, and external side effects still require review.",
            "- dontAsk: read-only and explicit allow rules can run; anything that would prompt is blocked instead of opening approval UI.",
            "- Protected paths are never auto-approved: .env*, .git, .agentlab, .mcp.json, .claude*, private keys, pem/key files, or paths outside the workspace.",
            "- If blocked: do not retry the same command. Explain the reason, choose a safer read-only or dry-run alternative, or ask the user for guidance.",
            "- For run_shell, always include command, purpose, and expected_effect. Keep purpose concise and explain what the command is meant to verify or change.",
            "- Brief progress text is welcome before a new phase, a long shell command, switching from exploration to edits, or reacting to failed tests. Do not narrate every read/search tool call.",
        ]
        return "\n".join(lines)

    def _format_agent_registry_snapshot(self) -> str:
        from agentlab.core.subagent import load_subagent_registry

        registry = load_subagent_registry(self.cwd)
        if not registry.profiles and not registry.errors:
            return ""
        lines = [
            "Available subagents:",
            "Use the Agent tool with agent=<name> when a subtask should run in an isolated subagent context.",
            "Use agent=research for external web/news/docs/competitor research that needs multiple sources; keep simple one-source lookup in the main agent with web_search/web_fetch.",
            "When Agent(agent=research) returns a compact handoff, trust that handoff and summarize it for the user instead of duplicating the same searches.",
            "Use read_artifact only with exact result_ref/transcript_ref/artifact_ref values returned by tools.",
            "Agent calls are synchronous by default. Use background=true only for independent work; custom profiles may explicitly default to background.",
            "Background workers send completion notifications. Do not poll agents/ files, list the agents directory, sleep, or run shell find/ls loops; use SendMessage(agent_id=..., wait=true) only when one specific result is required before proceeding.",
            "spawn_subagent and spawn_parallel_subagents are not available.",
        ]
        for profile in registry.list_profiles():
            source = "builtin" if profile.source == "builtin" else "project"
            description = " ".join((profile.description or "custom subagent").split())
            tools = ", ".join(sorted(profile.tools))
            reserved = " reserved" if profile.permission_mode.value != "plan" or profile.isolation.value != "readonly" else ""
            lines.append(f"- {profile.name} [{source}, {profile.permission_mode.value}, {profile.isolation.value}{reserved}]: {description} tools={tools}")
        if registry.errors:
            lines.append("Subagent config warnings:")
            lines.extend(f"- {self._relative_subagent_error(error)}" for error in registry.errors[:5])
        return "\n".join(lines)

    def _format_subagent_registry_snapshot(self) -> str:
        return self._format_agent_registry_snapshot()

    def _format_background_agent_snapshot(self) -> str:
        records = self.session.latest_agents()
        if not records:
            return ""
        visible = [
            record
            for record in records
            if record.status.value in {"queued", "running", "waiting_permission", "idle", "completed", "blocked", "failed", "paused"}
        ]
        if not visible:
            return ""
        active = [record for record in visible if record.status.value in {"queued", "running", "waiting_permission", "idle"}]
        recent_done = [record for record in visible if record.status.value in {"completed", "blocked", "failed", "paused"}][-5:]
        lines = [
            "Background subagents:",
            "Status source of truth for background subagents. Use SendMessage(agent_id=..., wait=true) to join a running worker or read a terminal result; do not poll result files.",
        ]
        if active:
            lines.append("Active:")
            for record in active[:8]:
                lines.append(self._format_agent_snapshot_item(record))
        if recent_done:
            lines.append("Recent:")
            for record in recent_done:
                lines.append(self._format_agent_snapshot_item(record))
        return "\n".join(lines)

    def _format_background_subagent_snapshot(self) -> str:
        return self._format_background_agent_snapshot()

    def _format_agent_snapshot_item(self, record: Any) -> str:
        task = " ".join(str(record.task or "").split())[:160]
        refs = []
        if record.result_ref:
            result_state = "ready" if record.status.value in {"completed", "blocked", "failed"} else "pending"
            refs.append(f"result={record.result_ref}({result_state})")
        if record.transcript_ref:
            refs.append(f"transcript={record.transcript_ref}")
        if record.waiting_for:
            refs.append(f"waiting_for={record.waiting_for}")
        if record.last_event:
            refs.append(f"last={str(record.last_event)[:160]}")
        suffix = " " + " ".join(refs) if refs else ""
        return f"- [{record.status.value}] {record.agent_id} {record.agent_name}: {task}{suffix}"

    def _format_subagent_snapshot_item(self, record: Any) -> str:
        return self._format_agent_snapshot_item(record)

    def _relative_subagent_error(self, error: str) -> str:
        text = " ".join(error.split())
        cwd_text = str(self.cwd)
        if cwd_text in text:
            text = text.replace(cwd_text + "/", "")
            text = text.replace(cwd_text, ".")
        return text[:240]

    def _format_task_snapshot(self) -> str:
        tasks = self.session.latest_tasks()
        if not tasks:
            return ""
        lines = ["Session task list:"]
        current = [task for task in tasks if task.status.value == "in_progress"]
        pending = [task for task in tasks if task.status.value == "pending"]
        completed = sum(1 for task in tasks if task.status.value == "completed")
        lines.append(f"Progress: {completed}/{len(tasks)} completed; in_progress={len(current)} pending={len(pending)}")
        lines.append("Use this as progress context; it should not override the user's current request.")
        for title, group, limit in [
            ("In progress", current, 2),
            ("Pending", pending, 3),
        ]:
            if not group:
                continue
            lines.append(f"{title}:")
            for task in group[:limit]:
                lines.extend(self._format_task_snapshot_item(task))
        recent_evidence = [(task, task.evidence[-1]) for task in tasks if task.evidence][-3:]
        if recent_evidence:
            lines.append("Recent task evidence:")
            for task, evidence in recent_evidence:
                lines.append(f"- {task.id}: {evidence.type} {evidence.status or ''} {evidence.summary[:180]}")
        return "\n".join(lines)

    def _format_task_snapshot_item(self, task: Any) -> list[str]:
        label = task.active_form if task.status.value == "in_progress" and task.active_form else task.subject
        dep_text = f" deps={','.join(task.depends_on)}" if task.depends_on else ""
        hint_text = f" hint={task.execution_hint.value}" if getattr(task, "execution_hint", None) and task.execution_hint.value != "auto" else ""
        group_text = f" group={task.parallel_group}" if getattr(task, "parallel_group", "") else ""
        lines = [f"- [{task.status.value}] {task.id} ({task.owner}){dep_text}{hint_text}{group_text}: {label}"]
        if getattr(task, "workspace_scope", None):
            lines.append(f"  scope: {', '.join(task.workspace_scope[:5])[:240]}")
        if task.acceptance_criteria:
            lines.append(f"  acceptance: {'; '.join(task.acceptance_criteria[:3])[:240]}")
        if task.verify_commands:
            lines.append(f"  verify: {' && '.join(task.verify_commands[:2])[:200]}")
        if task.blocker_reason:
            lines.append(f"  blocked: {task.blocker_reason[:200]}")
        if task.next_action:
            lines.append(f"  next: {task.next_action[:200]}")
        return lines

    def _format_plan_snapshot(self) -> str:
        latest = self.session.latest_plan()
        approved = self.session.latest_approved_plan()
        if latest is None and approved is None:
            return ""
        lines = ["Current approved plan:"]
        if approved is not None:
            lines.append("This approved plan is the durable execution contract. Follow its Validation and Done When sections before giving a final answer.")
            lines.append("If the user's latest message is an interruption or side question, answer it without discarding this plan; resume or ask how to proceed when appropriate.")
            lines.append("If implementation invalidates the plan, explain the mismatch and ask/replan instead of silently drifting.")
            lines.append(f"Approved plan {approved.plan_id}: {approved.title}")
            if approved.file_path:
                lines.append(f"  file: {approved.file_path}")
                lines.append(f"  workspace_file: {self._plan_workspace_file(approved.file_path)}")
            if approved.file_hash:
                lines.append(f"  hash: {approved.file_hash[:16]}")
            if approved.source:
                lines.append(f"  source: {approved.source}")
            lines.append(approved.markdown)
        if latest is not None and (approved is None or latest.plan_id != approved.plan_id):
            lines.append(f"Latest plan {latest.plan_id} [{latest.status.value}]: {latest.title}")
            if latest.file_path:
                lines.append(f"  file: {latest.file_path}")
                lines.append(f"  workspace_file: {self._plan_workspace_file(latest.file_path)}")
            if latest.file_hash:
                lines.append(f"  hash: {latest.file_hash[:16]}")
            if latest.source:
                lines.append(f"  source: {latest.source}")
            if latest.feedback:
                lines.append(f"Latest feedback: {latest.feedback[:500]}")
            lines.append(latest.markdown)
        return "\n".join(lines)

    def _summarize(self, messages: list[dict[str, Any]], focus: str = "", previous_summary: str = "") -> str:
        if not messages and not previous_summary and self.session.latest_approved_plan() is None:
            return ""
        lines = ["Context compaction summary:"]
        if focus:
            lines.append(f"Focus: {focus}")
        if previous_summary:
            lines.extend(
                [
                    "Anchored previous summary:",
                    previous_summary.strip(),
                ]
            )
        lines.extend(
            [
                "## Goal",
                *self._message_lines(messages, {"user"}, 4),
                "## Active Approved Plan",
                *self._plan_summary_lines(),
                "## Constraints & Preferences",
                *self._constraint_lines(messages, 4),
                "## Progress",
                *self._message_lines(messages, {"assistant"}, 6),
                "## Key Decisions",
                *self._decision_lines(messages, 6),
                "## Relevant Files",
                *self._file_lines(messages, 12),
                "## Tests & Verification",
                *self._test_lines(messages, 6),
                "## Blockers",
                *self._blocker_lines(messages, 4),
                "## Next Steps",
                *self._message_lines(messages[-6:], {"user", "assistant"}, 4),
            ]
        )
        return "\n".join(lines)

    def _plan_summary_lines(self) -> list[str]:
        plan = self.session.latest_approved_plan()
        if plan is None:
            return ["- none"]
        lines = [f"- {plan.plan_id}: {plan.title}"]
        if plan.file_path:
            lines.append(f"- file: {plan.file_path}")
        sections = self._extract_plan_sections(plan.markdown, {"Goal", "Validation", "Done When", "Risks / Questions"})
        for title, body in sections:
            lines.append(f"- {title}: {self._single_line(body)[:360]}")
        if len(lines) == 1 and plan.markdown:
            lines.append(f"- summary: {self._single_line(plan.markdown)[:360]}")
        return lines

    def _extract_plan_sections(self, markdown: str, wanted: set[str]) -> list[tuple[str, str]]:
        sections: list[tuple[str, list[str]]] = []
        current_title = ""
        current_lines: list[str] = []
        for raw in markdown.splitlines():
            stripped = raw.strip()
            if stripped.startswith("#"):
                title = stripped.lstrip("#").strip()
                if current_title:
                    sections.append((current_title, current_lines))
                current_title = title
                current_lines = []
                continue
            if current_title:
                current_lines.append(raw)
        if current_title:
            sections.append((current_title, current_lines))
        result: list[tuple[str, str]] = []
        normalized_wanted = {self._normalize_section_title(item) for item in wanted}
        for title, body_lines in sections:
            if self._normalize_section_title(title) in normalized_wanted:
                body = "\n".join(line.strip() for line in body_lines if line.strip()).strip()
                if body:
                    result.append((title, body))
        return result

    def _fit_summary_to_budget(self, summary: str) -> str:
        budget_tokens = self.compact_target_tokens()
        budget_chars = max(512, budget_tokens * 4)
        if len(summary) <= budget_chars:
            return summary
        lines = summary.splitlines()
        header_lines = [lines[0]] if lines else []
        if len(lines) > 1 and lines[1].startswith("Focus:"):
            header_lines.append(lines[1])
        if "Anchored previous summary:" in lines:
            index = lines.index("Anchored previous summary:")
            header_lines.append(lines[index])
            for line in lines[index + 1 :]:
                if line.startswith("## "):
                    break
                if line.strip():
                    header_lines.append(line)
        header = "\n".join(header_lines)
        remaining = max(0, budget_chars - len(header) - 80)
        body = summary[len(header) : len(header) + remaining].strip()
        parts = [header]
        if body:
            parts.append(body)
        parts.append("- summary truncated to fit target context budget")
        return "\n".join(parts)

    def _plan_workspace_file(self, file_path: str) -> str:
        path = Path(file_path)
        if path.is_absolute():
            try:
                return path.resolve().relative_to(self.cwd.resolve()).as_posix()
            except ValueError:
                return path.as_posix()
        if path.parts[:2] == (".agentlab", "sessions"):
            return path.as_posix()
        return (Path(".agentlab") / "sessions" / self.session.session_id / path).as_posix()

    def _retained_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not messages:
            return []
        budget = self.recent_tail_token_budget()
        retained: list[dict[str, Any]] = []
        total = 0
        for message in reversed(messages):
            prepared = self._prepare_message(message, recent_tool_index=1)
            tokens = int(prepared.get("estimated_tokens") or estimate_tokens(str(prepared.get("content", ""))))
            if retained and total + tokens > budget:
                break
            retained.append(message)
            total += tokens
        if not retained:
            retained.append(messages[-1])
        minimum = max(1, self.run_config.recent_turns_to_keep * 2)
        if len(retained) < minimum:
            retained_ids = {id(message) for message in retained}
            for message in reversed(messages):
                if id(message) in retained_ids:
                    continue
                prepared = self._prepare_message(message, recent_tool_index=1)
                tokens = int(prepared.get("estimated_tokens") or estimate_tokens(str(prepared.get("content", ""))))
                if total + tokens > max(budget, self.context_token_budget()):
                    continue
                retained.append(message)
                retained_ids.add(id(message))
                total += tokens
                if len(retained) >= minimum:
                    break
        retained.reverse()
        return retained

    def _prepare_active_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        prepared: list[dict[str, Any]] = []
        tool_seen = 0
        for message in reversed(messages):
            if message.get("role") == "tool":
                tool_seen += 1
            copy = self._prepare_message(message, recent_tool_index=tool_seen)
            prepared.append(copy)
        prepared.reverse()
        return prepared

    def _prepare_message(self, message: dict[str, Any], *, recent_tool_index: int) -> dict[str, Any]:
        copy = dict(message)
        metadata = dict(copy.get("metadata") or {})
        content = str(copy.get("content", ""))
        if copy.get("role") == "tool":
            should_clear = (
                recent_tool_index > self.run_config.recent_tool_results_to_keep
                or estimate_tokens(content) > self.run_config.tool_result_token_limit
                or len(content) > self.run_config.tool_result_token_limit * 4
            )
            if should_clear:
                content = self._cleared_tool_content(copy)
                copy["content"] = content
                metadata["context_cleared"] = True
        elif estimate_tokens(content) > self.run_config.single_item_token_limit:
            content = self._truncate_content(content, self.run_config.single_item_token_limit)
            copy["content"] = content
            metadata["context_truncated"] = True
        copy["metadata"] = metadata
        copy["char_count"] = len(str(copy.get("content", "")))
        copy["estimated_tokens"] = estimate_tokens(str(copy.get("content", "")))
        return copy

    def _cleared_tool_result_ids(self, messages: list[dict[str, Any]]) -> list[str]:
        return [
            str(message.get("tool_call_id") or message.get("id"))
            for message in messages
            if message.get("role") == "tool" and (message.get("tool_call_id") or message.get("id"))
        ]

    def _cleared_tool_content(self, message: dict[str, Any]) -> str:
        content = str(message.get("content", ""))
        metadata = dict(message.get("metadata") or {})
        digest = hashlib.sha256(content.encode("utf-8", errors="replace")).hexdigest()[:16]
        summary = {
            "status": self._first_line(content),
            "tool": message.get("name") or metadata.get("tool_name") or "",
            "tool_call_id": message.get("tool_call_id") or metadata.get("tool_call_id") or "",
            "chars": len(content),
            "lines": content.count("\n") + (1 if content else 0),
            "sha256": digest,
            "files_read": metadata.get("files_read", []),
            "files_modified": metadata.get("files_modified", []),
            "truncated": metadata.get("truncated", False),
            "note": "Older or large tool result cleared from active context; full content remains in tool-results when spilled, otherwise in the transcript.",
        }
        return "context_cleared_tool_result=" + json.dumps(summary, ensure_ascii=False)

    def _truncate_content(self, content: str, max_tokens: int) -> str:
        max_chars = max(0, max_tokens * 4)
        if len(content) <= max_chars:
            return content
        keep = max(0, (max_chars - 96) // 2)
        return content[:keep] + "\n[...context_truncated...]\n" + content[-keep:]

    def _serialize_messages(self, messages: list[dict[str, Any]]) -> str:
        lines: list[str] = []
        for message in self._prepare_active_messages(messages):
            role = message.get("role", "message")
            name = message.get("name") or ""
            prefix = f"[{role}{':' + name if name else ''}]"
            lines.append(f"{prefix} {self._single_line(str(message.get('content', '')))[:1000]}")
        return "\n\n".join(lines)

    def _message_lines(self, messages: list[dict[str, Any]], roles: set[str], limit: int) -> list[str]:
        lines: list[str] = []
        for message in messages:
            if message.get("role") not in roles:
                continue
            content = self._single_line(str(message.get("content", "")))
            if content:
                lines.append(f"- {message.get('role')}: {content[:320]}")
            if len(lines) >= limit:
                break
        return lines or ["- none recorded"]

    def _tool_lines(self, messages: list[dict[str, Any]], limit: int) -> list[str]:
        lines: list[str] = []
        for message in messages:
            if message.get("role") != "tool":
                continue
            metadata = dict(message.get("metadata") or {})
            name = message.get("name") or metadata.get("tool_name") or "tool"
            content = self._single_line(str(message.get("content", "")))
            lines.append(f"- {name}: {content[:240]}")
            if len(lines) >= limit:
                break
        return lines or ["- none recorded"]

    def _constraint_lines(self, messages: list[dict[str, Any]], limit: int) -> list[str]:
        keywords = ("must", "should", "不要", "必须", "需要", "希望", "prefer", "constraint", "要求")
        return self._keyword_lines(messages, {"user", "system"}, keywords, limit)

    def _decision_lines(self, messages: list[dict[str, Any]], limit: int) -> list[str]:
        keywords = ("decid", "choose", "because", "方案", "决定", "取舍", "原因", "改成")
        return self._keyword_lines(messages, {"assistant"}, keywords, limit)

    def _file_lines(self, messages: list[dict[str, Any]], limit: int) -> list[str]:
        files: list[str] = []
        seen: set[str] = set()
        for message in messages:
            metadata = dict(message.get("metadata") or {})
            for key in ("files_read", "files_modified"):
                for path in metadata.get(key, []) or []:
                    value = str(path)
                    if value and value not in seen:
                        seen.add(value)
                        files.append(f"- {value}: {key}")
                    if len(files) >= limit:
                        return files
        return files or ["- none recorded"]

    def _test_lines(self, messages: list[dict[str, Any]], limit: int) -> list[str]:
        keywords = ("pytest", "test", "uv run", "failed", "passed", "验证", "测试", "失败", "通过")
        return self._keyword_lines(messages, {"assistant", "tool"}, keywords, limit)

    def _blocker_lines(self, messages: list[dict[str, Any]], limit: int) -> list[str]:
        keywords = ("blocked", "error", "failed", "cannot", "无法", "错误", "失败", "阻塞")
        return self._keyword_lines(messages, {"assistant", "tool"}, keywords, limit)

    def _keyword_lines(self, messages: list[dict[str, Any]], roles: set[str], keywords: tuple[str, ...], limit: int) -> list[str]:
        lines: list[str] = []
        lowered = tuple(keyword.lower() for keyword in keywords)
        for message in messages:
            if message.get("role") not in roles:
                continue
            content = self._single_line(str(message.get("content", "")))
            if not content:
                continue
            if any(keyword in content.lower() for keyword in lowered):
                lines.append(f"- {content[:320]}")
            if len(lines) >= limit:
                break
        return lines or ["- none recorded"]

    def _format_compaction_summary(self, summary: str) -> str:
        return "Previous conversation was compacted. Use this as durable context, then continue from the active messages.\n\n" + summary

    def _resolved_strategy(self) -> str:
        strategy = self.run_config.compaction_strategy
        return "local" if strategy == "auto" else strategy

    def _single_line(self, value: str) -> str:
        return " ".join(value.strip().split())

    def _normalize_section_title(self, value: str) -> str:
        normalized = " ".join(value.strip().lower().replace("_", " ").replace("-", " ").replace("/", " ").split())
        aliases = {
            "acceptance criteria": "done when",
            "done criteria": "done when",
            "done when": "done when",
            "goal": "goal",
            "open questions": "risks / questions",
            "purpose": "goal",
            "risks and questions": "risks / questions",
            "risks questions": "risks / questions",
            "test plan": "validation",
            "validation": "validation",
            "verification": "validation",
        }
        return aliases.get(normalized, normalized)

    def _first_line(self, value: str) -> str:
        return value.strip().splitlines()[0][:160] if value.strip() else ""

"""Context assembly and compaction helpers."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentlab.config import AUTO_COMPACT_THRESHOLD, CONTEXT_WINDOW_CHARS
from agentlab.core.models import AgentRunConfig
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
class ContextManager:
    cwd: Path
    session: SessionStore
    system_prompt: str
    project_files: list[str] = field(default_factory=lambda: list(DEFAULT_PROJECT_FILES))
    context_window_chars: int = CONTEXT_WINDOW_CHARS
    auto_compact_threshold: float = AUTO_COMPACT_THRESHOLD
    run_config: AgentRunConfig = field(default_factory=AgentRunConfig)

    def build_messages(self, *, include_project_files: bool = True) -> list[dict[str, Any]]:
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
        trigger = self.run_config.compact_trigger_ratio or self.auto_compact_threshold
        return self.estimate_tokens(self.build_messages(include_project_files=False)) >= int(self.context_token_budget() * trigger)

    def compact(self, focus: str = "") -> CompactedContext:
        messages = self.session.active_messages_after_compaction()
        retained = self._retained_messages(messages)
        source = [message for message in messages if str(message.get("id", "")) not in {str(item.get("id", "")) for item in retained}]
        summary = self._fit_summary_to_budget(self._summarize(messages, focus))
        cleared_tool_results = self._cleared_tool_result_ids(source)
        before_window = self.build_messages(include_project_files=True)
        payload = {
            "strategy": self._resolved_strategy(),
            "focus": focus,
            "summary": summary,
            "source_message_ids": [str(message.get("id", "")) for message in source if message.get("id")],
            "retained_message_ids": [str(message.get("id", "")) for message in retained if message.get("id")],
            "cleared_tool_results": cleared_tool_results,
            "before_chars": self.estimate_chars(before_window),
            "before_tokens": self.estimate_tokens(before_window),
        }
        compacted = self._base_messages(include_project_files=True)
        if summary:
            compacted.append({"role": "system", "content": self._format_compaction_summary(summary)})
        compacted.extend(self._prepare_active_messages(retained))
        payload["after_chars"] = self.estimate_chars(compacted)
        payload["after_tokens"] = self.estimate_tokens(compacted)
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
        return sum(int(message.get("estimated_tokens") or estimate_tokens(str(message.get("content", "")))) for message in messages)

    def context_token_budget(self) -> int:
        return max(1, self.context_window_chars // 4)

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
        task_snapshot = self._format_task_snapshot()
        if task_snapshot:
            messages.append({"role": "system", "content": task_snapshot})
        return messages

    def _format_task_snapshot(self) -> str:
        tasks = self.session.latest_tasks()
        if not tasks:
            return ""
        lines = ["Current backend task list:"]
        for task in tasks:
            label = task.active_form if task.status.value == "in_progress" and task.active_form else task.subject
            lines.append(f"- [{task.status.value}] {task.id} ({task.owner}): {label}")
            if task.description:
                lines.append(f"  {task.description[:240]}")
        return "\n".join(lines)

    def _summarize(self, messages: list[dict[str, Any]], focus: str = "") -> str:
        if not messages:
            return ""
        lines = ["Context compaction summary:"]
        if focus:
            lines.append(f"Focus: {focus}")
        lines.extend(
            [
                "Goals and user intent:",
                *self._message_lines(messages, {"user"}, 4),
                "Assistant decisions and progress:",
                *self._message_lines(messages, {"assistant"}, 6),
                "Tool/file activity:",
                *self._tool_lines(messages, 8),
                "Current next-step hints:",
                *self._message_lines(messages[-6:], {"user", "assistant"}, 4),
            ]
        )
        return "\n".join(lines)

    def _fit_summary_to_budget(self, summary: str) -> str:
        budget_tokens = max(16, int(self.context_token_budget() * self.run_config.compact_target_ratio))
        budget_chars = budget_tokens * 4
        if len(summary) <= budget_chars:
            return summary
        lines = summary.splitlines()
        header = "\n".join(lines[:2]) if len(lines) > 1 and lines[1].startswith("Focus:") else lines[0]
        remaining = max(0, budget_chars - len(header) - 80)
        body = summary[len(header) : len(header) + remaining].strip()
        parts = [header]
        if body:
            parts.append(body)
        parts.append("- summary truncated to fit target context budget")
        return "\n".join(parts)

    def _retained_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        keep = max(1, self.run_config.recent_turns_to_keep * 2)
        return messages[-keep:]

    def _prepare_active_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        prepared: list[dict[str, Any]] = []
        tool_seen = 0
        for message in reversed(messages):
            copy = dict(message)
            metadata = dict(copy.get("metadata") or {})
            if copy.get("role") == "tool":
                tool_seen += 1
                should_clear = tool_seen > self.run_config.recent_tool_results_to_keep or len(str(copy.get("content", ""))) > 4000
                if should_clear:
                    copy["content"] = self._cleared_tool_content(copy)
                    metadata["context_cleared"] = True
            copy["metadata"] = metadata
            prepared.append(copy)
        prepared.reverse()
        return prepared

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
            "note": "Older or large tool result cleared from active context; full content remains in session JSONL.",
        }
        return "context_cleared_tool_result=" + json.dumps(summary, ensure_ascii=False)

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

    def _format_compaction_summary(self, summary: str) -> str:
        return "Previous conversation was compacted. Use this as durable context, then continue from the active messages.\n\n" + summary

    def _resolved_strategy(self) -> str:
        strategy = self.run_config.compaction_strategy
        return "local" if strategy == "auto" else strategy

    def _single_line(self, value: str) -> str:
        return " ".join(value.strip().split())

    def _first_line(self, value: str) -> str:
        return value.strip().splitlines()[0][:160] if value.strip() else ""

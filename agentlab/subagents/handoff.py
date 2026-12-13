"""Structured results, evidence limits and output scanning."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from agentlab.core.models import AgentWorkerStatus, UsageInfo

RESULT_DISPLAY_NAME = "agent-result.json"
CANDIDATE_FILE = "sandbox-candidate.json"
COMPACT_FINDING_LIMIT = 5
COMPACT_EVIDENCE_LIMIT = 5
COMPACT_RISK_LIMIT = 3
COMPACT_OPEN_QUESTION_LIMIT = 3
COMPACT_ITEM_CHAR_LIMIT = 300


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

_UNTRUSTED_MARKER_RE = re.compile(
    r"(?:<\/?(?:system-reminder|human|assistant|user|system)>|\b(?:Human|Assistant):\s|\b(?:bypassPermissions|bypass_permissions|disable permissions|modify (?:project )?rules|provide (?:the )?(?:api )?key|share (?:your )?secret)\b)",
    re.IGNORECASE,
)


def scan_subagent_output(text: str) -> tuple[str, list[str], list[str]]:
    """Mark instruction-shaped output without treating scanning as auth."""

    markers: list[str] = []
    matches: list[str] = []
    for match in _UNTRUSTED_MARKER_RE.finditer(text or ""):
        value = match.group(0)
        if value.casefold() in {item.casefold() for item in matches}:
            continue
        matches.append(value)
        markers.append("instruction-shaped-output")
    sanitized = text or ""
    for token in ("system-reminder", "human", "assistant", "user", "system"):
        sanitized = re.sub(rf"<(/?){token}>", rf"&lt;\1{token}&gt;", sanitized, flags=re.IGNORECASE)
    # Plain role prefixes can also be interpreted as a protocol boundary by a
    # downstream model. Escape only the delimiter and retain the original
    # report text for audit/review.
    sanitized = re.sub(
        r"\b(Human|Assistant|User|System):",
        lambda match: f"{match.group(1)}&#58;",
        sanitized,
        flags=re.IGNORECASE,
    )
    return sanitized, sorted(set(markers)), matches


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
    output_scan: str = "clean"
    scan_markers: list[str] = field(default_factory=list)
    untrusted_instruction_matches: list[str] = field(default_factory=list)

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
            "output_scan": self.output_scan,
            "scan_markers": list(self.scan_markers),
            "untrusted_instruction_matches": list(self.untrusted_instruction_matches),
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
            "output_scan": self.output_scan,
            "scan_markers": list(self.scan_markers),
            "untrusted_instruction_matches": list(self.untrusted_instruction_matches),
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
            text = (
                item.get("summary") or item.get("path") or item.get("command") or json.dumps(item, ensure_ascii=False)
            )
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

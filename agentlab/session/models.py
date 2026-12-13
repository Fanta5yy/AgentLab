"""会话事件、计划与回滚结果的数据模型。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agentlab.storage.transcript import SCHEMA_VERSION

SESSION_SCHEMA_VERSION = SCHEMA_VERSION


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    ascii_chars = sum(1 for char in text if ord(char) < 128)
    non_ascii = len(text) - ascii_chars
    return max(1, (ascii_chars + 3) // 4 + non_ascii)


@dataclass(slots=True)
class SessionEvent:
    type: str
    payload: dict[str, Any]
    created_at: str
    entry_id: str = ""


@dataclass(frozen=True, slots=True)
class RewindCandidate:
    """One user turn that can be selected from the rewind UI."""

    checkpoint_id: str
    message_id: str
    entry_id: str
    prompt: str
    created_at: str
    changed_files: int
    additions: int
    deletions: int
    binary_files: int
    has_code_changes: bool


@dataclass(frozen=True, slots=True)
class RunDiffSummary:
    """Cheap index data for one reviewable AgentLab run.

    The summary reads transaction metadata only. Artifact payloads remain lazy
    until the TUI enters the corresponding ``Tn`` source.
    """

    run_id: str
    prompt: str
    changed_files: int
    additions: int
    deletions: int
    transaction_ids: tuple[str, ...]


@dataclass(slots=True)
class CompactionRecord:
    compaction_id: str
    strategy: str = "local"
    direction: str = "full"
    initiation: str = "manual"
    cause: str = "proactive"
    focus: str = ""
    summary: str = ""
    summary_markdown: str = ""
    phase: str = ""
    source_message_ids: list[str] = field(default_factory=list)
    preserved_prefix_message_ids: list[str] = field(default_factory=list)
    preserved_suffix_message_ids: list[str] = field(default_factory=list)
    active_projection: list[dict[str, Any]] = field(default_factory=list)
    pivot_message_id: str = ""
    lineage: dict[str, Any] = field(default_factory=dict)
    cleared_tool_results: list[str] = field(default_factory=list)
    before_chars: int = 0
    after_chars: int = 0
    before_tokens: int = 0
    after_tokens: int = 0
    active_tokens_before: int = 0
    active_tokens_after: int = 0
    model_context_window_tokens: int = 0
    effective_context_window_tokens: int = 0
    target_tokens: int = 0
    compaction_usage: dict[str, Any] = field(default_factory=dict)
    media_degraded: list[str] = field(default_factory=list)
    provider_capabilities: dict[str, Any] = field(default_factory=dict)
    quality_warnings: list[str] = field(default_factory=list)
    provider_items: list[dict[str, Any]] = field(default_factory=list)
    opaque_state: dict[str, Any] = field(default_factory=dict)
    pre_tokens: int = 0
    post_tokens: int = 0
    summary_tokens: int = 0
    messages_summarized: int = 0
    last_pre_compact_message_id: str = ""
    summary_message_id: str = ""
    pre_compact_discovered_tools: list[str] = field(default_factory=list)
    restore_failed: bool = False
    restore_warnings: list[str] = field(default_factory=list)
    tokens_freed: int = 0
    duration_ms: int = 0
    cache_hit_tokens: int = 0
    cache_miss_tokens: int = 0
    created_at: str = ""


@dataclass(slots=True)
class ApplyTransactionFile:
    path: str
    before_exists: bool
    before_content: str = ""
    before_hash: str = ""
    after_exists: bool = False
    after_content: str = ""
    after_hash: str = ""


@dataclass(slots=True)
class ApplyTransactionRecord:
    transaction_id: str
    label: str
    files: list[ApplyTransactionFile]
    created_at: str
    status: str = "applied"
    undone_at: str = ""


@dataclass(slots=True)
class PlanState:
    slug: str
    status: str
    markdown: str = ""
    sha256: str = ""
    feedback: str = ""
    approved_entry_id: str = ""
    updated_at: str = ""
    integrity_warning: str = ""

    @property
    def title(self) -> str:
        for line in self.markdown.splitlines():
            if line.startswith("#"):
                return line.lstrip("# ").strip()
        return self.slug


def restored_shell_domains(events: list[SessionEvent]) -> set[str]:
    """Only explicit session grants survive. Call-scoped permissions never do."""
    return {
        host
        for event in events
        if event.type == "shell_domain_decision" and event.payload.get("decision") == "session_allow"
        if (host := str(event.payload.get("host") or "").strip().lower().rstrip("."))
    }

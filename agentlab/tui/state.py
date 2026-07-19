"""Pure data state for the TUI V2 projection."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from time import monotonic
from typing import Any
from uuid import uuid4


class TranscriptKind(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"
    THINKING = "thinking"
    TOOL = "tool"
    TOOL_GROUP = "tool_group"
    STATUS = "status"
    TASKS = "tasks"
    SUBAGENT = "subagent"
    PLAN = "plan"
    COMPACTION = "compaction"


class ComposerMode(StrEnum):
    PROMPT = "prompt"
    SHELL = "shell"
    APPROVAL = "approval"
    QUESTION = "question"
    PLAN_REVIEW = "plan_review"
    SANDBOX_REVIEW = "sandbox_review"


class ThemeMode(StrEnum):
    AUTO = "auto"
    DARK = "dark"
    LIGHT = "light"


@dataclass(slots=True)
class PromptSubmission:
    display_text: str
    model_text: str
    shell: bool = False
    submission_id: str = field(default_factory=lambda: f"prompt-{uuid4().hex[:12]}")


@dataclass(slots=True)
class QueueItem:
    submission: PromptSubmission
    created_at: float = field(default_factory=monotonic)
    status: str = "queued"


@dataclass(slots=True)
class TranscriptEntry:
    id: str
    kind: TranscriptKind
    run_id: str = ""
    model_call: int = 0
    step_key: str = ""
    title: str = ""
    content: str = ""
    status: str = ""
    tool_call_id: str = ""
    tool_name: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    member_ids: list[str] = field(default_factory=list)
    streaming: bool = False
    expanded: bool = True
    revision: int = 0

    def touch(self) -> None:
        self.revision += 1


@dataclass(slots=True)
class TranscriptState:
    entries: dict[str, TranscriptEntry] = field(default_factory=dict)
    order: list[str] = field(default_factory=list)
    run_order: list[str] = field(default_factory=list)
    mounted_rounds: int = 15
    follow: bool = True
    all_steps_expanded: bool = False

    def upsert(self, entry: TranscriptEntry) -> TranscriptEntry:
        current = self.entries.get(entry.id)
        if current is None:
            self.entries[entry.id] = entry
            self.order.append(entry.id)
            if entry.run_id and entry.kind == TranscriptKind.USER and entry.run_id not in self.run_order:
                self.run_order.append(entry.run_id)
            return entry
        return current

    def visible_ids(self) -> list[str]:
        if len(self.run_order) <= self.mounted_rounds:
            return list(self.order)
        mounted = set(self.run_order[-self.mounted_rounds :])
        return [entry_id for entry_id in self.order if not self.entries[entry_id].run_id or self.entries[entry_id].run_id in mounted]

    def load_older(self, rounds: int = 15) -> bool:
        before = self.mounted_rounds
        self.mounted_rounds = min(len(self.run_order), self.mounted_rounds + max(1, rounds))
        return self.mounted_rounds != before


@dataclass(slots=True)
class ActivityItem:
    id: str
    label: str
    detail: str = ""
    status: str = "running"
    revision: int = 0


@dataclass(slots=True)
class LivePaneState:
    run_id: str = ""
    items: dict[str, ActivityItem] = field(default_factory=dict)
    order: list[str] = field(default_factory=list)
    visible: bool = False


@dataclass(slots=True)
class ComposerState:
    mode: ComposerMode = ComposerMode.PROMPT
    draft: str = ""
    saved_draft: str = ""
    placeholder: str = "Ask AgentLab, type / for commands"
    decision_id: str = ""
    decision_payload: dict[str, Any] = field(default_factory=dict)
    completion_kind: str = ""
    completion_items: list[dict[str, str]] = field(default_factory=list)
    completion_index: int = 0


@dataclass(slots=True)
class QueueState:
    items: list[QueueItem] = field(default_factory=list)


@dataclass(slots=True)
class WorkspaceState:
    tasks: dict[str, dict[str, Any]] = field(default_factory=dict)
    task_order: list[str] = field(default_factory=list)
    agents: dict[str, dict[str, Any]] = field(default_factory=dict)
    agent_order: list[str] = field(default_factory=list)
    pane_visible: bool = True
    tasks_expanded: bool = True
    agents_expanded: bool = True


@dataclass(slots=True)
class NavigationState:
    view: str = "main"
    selected_subagent_id: str = ""
    selected_diff: dict[str, Any] = field(default_factory=dict)
    interrupt_armed_at: float = 0.0


@dataclass(slots=True)
class FooterState:
    mode: str = "default"
    model: str = ""
    cwd: str = ""
    git_branch: str = "no-git"
    busy: bool = False
    active_tasks: int = 0
    active_agents: int = 0
    context_tokens: int = 0
    context_window: int = 0
    notice: str = ""


@dataclass(slots=True)
class ThemeState:
    configured: ThemeMode = ThemeMode.AUTO
    resolved: ThemeMode = ThemeMode.DARK


@dataclass(slots=True)
class AppState:
    transcript: TranscriptState = field(default_factory=TranscriptState)
    live: LivePaneState = field(default_factory=LivePaneState)
    composer: ComposerState = field(default_factory=ComposerState)
    queue: QueueState = field(default_factory=QueueState)
    workspace: WorkspaceState = field(default_factory=WorkspaceState)
    navigation: NavigationState = field(default_factory=NavigationState)
    footer: FooterState = field(default_factory=FooterState)
    theme: ThemeState = field(default_factory=ThemeState)

    def assert_pure_data(self) -> None:
        """Fail fast if a widget or Future is accidentally stored in state."""

        import asyncio

        from textual.widget import Widget

        stack: list[Any] = [self]
        seen: set[int] = set()
        while stack:
            value = stack.pop()
            marker = id(value)
            if marker in seen:
                continue
            seen.add(marker)
            if isinstance(value, (Widget, asyncio.Future)):
                raise TypeError(f"AppState cannot contain {type(value).__name__}")
            if hasattr(value, "__dataclass_fields__"):
                stack.extend(getattr(value, name) for name in value.__dataclass_fields__)
            elif isinstance(value, dict):
                stack.extend(value.values())
            elif isinstance(value, (list, tuple, set)):
                stack.extend(value)

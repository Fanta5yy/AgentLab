"""Focused diff and subagent detail screens."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, VerticalScroll
from textual.screen import Screen
from textual.widgets import Input, Static

from agentlab.core.diff import DiffFile, DiffSet, unified_file
from agentlab.session_runtime import RewindCandidate
from agentlab.tui.clipboard import copy_to_system_clipboard
from agentlab.tui.components import TranscriptEntryWidget
from agentlab.tui.events import entry_is_hidden_by_group
from agentlab.tui.palette import palette_for
from agentlab.tui.renderers import default_tool_renderers
from agentlab.tui.state import AgentViewState, AppState, SubagentDetail


@dataclass(frozen=True, slots=True)
class CommandPanelItem:
    label: str
    value: str = ""
    detail: str = ""
    disabled: bool = False


class CommandPanelScreen(Screen[str | None]):
    """Small reusable keyboard menu for slash-command secondary actions."""

    BINDINGS = [
        Binding("escape", "dismiss", "Close"),
        Binding("up", "previous", "Previous", show=False),
        Binding("down", "next", "Next", show=False),
        Binding("enter", "select", "Select"),
    ]

    def __init__(self, title: str, items: list[CommandPanelItem], *, footer: str = "Enter select  Esc close") -> None:
        super().__init__()
        self.title_text = title
        self.items = items
        self.footer = footer
        self.selected = 0

    def compose(self) -> ComposeResult:
        yield Static("", id="command-panel-title", classes="screen-title")
        with VerticalScroll(id="command-panel-scroll", classes="screen-body"):
            yield Static("", id="command-panel-items")
        yield Static("", id="command-panel-footer", classes="screen-footer")

    def on_mount(self) -> None:
        self._sync()

    def action_previous(self) -> None:
        if self.items:
            self.selected = (self.selected - 1) % len(self.items)
            self._sync()

    def action_next(self) -> None:
        if self.items:
            self.selected = (self.selected + 1) % len(self.items)
            self._sync()

    def action_select(self) -> None:
        if not self.items:
            return
        item = self.items[self.selected]
        if item.disabled:
            self.query_one("#command-panel-footer", Static).update(item.detail or "This command is not available yet.")
            return
        self.dismiss(item.value or None)

    def _sync(self) -> None:
        colors = palette_for(self.app.state)  # type: ignore[attr-defined]
        title = Text(self.title_text, style=f"bold {colors.primary}")
        self.query_one("#command-panel-title", Static).update(title)
        body = Text()
        for index, item in enumerate(self.items):
            if index:
                body.append("\n")
            marker = "❯ " if index == self.selected else "  "
            style = "reverse" if index == self.selected else colors.text
            if item.disabled:
                style = colors.text_dim
            body.append(marker + item.label, style=style)
            if item.detail:
                body.append(f"  {item.detail}", style=colors.text_dim)
        self.query_one("#command-panel-items", Static).update(body or Text("No entries", style=colors.text_dim))
        self.query_one("#command-panel-footer", Static).update(Text(self.footer, style=colors.text_dim))


class RewindCheckpointScreen(Screen[str | None]):
    """A pure, scrollable projection of active-branch rewind candidates."""

    BINDINGS = [
        Binding("escape", "dismiss", "Close", priority=True),
        Binding("up", "previous", "Previous", show=False, priority=True),
        Binding("down", "next", "Next", show=False, priority=True),
        Binding("enter", "select", "Select", priority=True),
    ]

    def __init__(self, candidates: list[RewindCandidate]) -> None:
        super().__init__()
        self.candidates = candidates
        self.selected = 0

    def compose(self) -> ComposeResult:
        yield Static("Rewind to a message", id="rewind-checkpoint-title", classes="screen-title")
        with VerticalScroll(id="rewind-checkpoint-scroll", classes="screen-body"):
            yield Static("", id="rewind-checkpoint-items")
        yield Static("Up/Down select  Enter continue  Esc close", id="rewind-checkpoint-footer", classes="screen-footer")

    def on_mount(self) -> None:
        self._sync()

    def action_previous(self) -> None:
        if self.candidates:
            self.selected = (self.selected - 1) % len(self.candidates)
            self._sync()

    def action_next(self) -> None:
        if self.candidates:
            self.selected = (self.selected + 1) % len(self.candidates)
            self._sync()

    def action_select(self) -> None:
        if self.candidates:
            self.dismiss(self.candidates[self.selected].checkpoint_id)

    def _sync(self) -> None:
        colors = palette_for(self.app.state)  # type: ignore[attr-defined]
        body = Text()
        for index, candidate in enumerate(self.candidates):
            if index:
                body.append("\n")
            selected = index == self.selected
            prompt = " ".join(candidate.prompt.split()) or "(empty prompt)"
            if len(prompt) > 96:
                prompt = prompt[:93].rstrip() + "..."
            body.append("❯ " if selected else "  ", style=colors.accent if selected else colors.text)
            body.append(prompt, style="reverse" if selected else colors.text)
            detail = f"{candidate.created_at}  {candidate.changed_files} files  +{candidate.additions} -{candidate.deletions}"
            if not candidate.has_code_changes:
                detail += "  no tracked code changes"
            elif candidate.binary_files:
                detail += f"  {candidate.binary_files} binary"
            body.append("\n    " + detail, style=colors.text_dim)
        if not body.plain:
            body.append("No messages can be rewound in this session.", style=colors.text_dim)
        self.query_one("#rewind-checkpoint-items", Static).update(body)
        if self.candidates:
            self.query_one("#rewind-checkpoint-scroll", VerticalScroll).scroll_to(y=self.selected * 2, animate=False)


class ResumeSessionScreen(Screen[str | None]):
    """Searchable session picker used by the in-session /resume command."""

    BINDINGS = [
        Binding("escape", "dismiss", "Close", priority=True),
        Binding("up", "previous", "Previous", show=False, priority=True),
        Binding("down", "next", "Next", show=False, priority=True),
        Binding("enter", "select", "Resume", priority=True),
    ]

    def __init__(self, items: list[CommandPanelItem]) -> None:
        super().__init__()
        self.items = items
        self.filtered_items = items
        self.selected = 0

    def compose(self) -> ComposeResult:
        yield Static("Resume conversation", id="resume-session-title", classes="screen-title")
        yield Input(placeholder="Search by title or session ID", id="resume-session-search")
        with VerticalScroll(id="resume-session-scroll", classes="screen-body"):
            yield Static("", id="resume-session-items")
        yield Static("Type to filter  Up/Down select  Enter resume  Esc close", id="resume-session-footer", classes="screen-footer")

    def on_mount(self) -> None:
        self._sync()
        self.query_one(Input).focus()

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id != "resume-session-search":
            return
        query = event.value.casefold().strip()
        self.filtered_items = [
            item
            for item in self.items
            if query in f"{item.label} {item.value} {item.detail}".casefold()
        ]
        self.selected = 0
        self._sync()

    def action_previous(self) -> None:
        if self.filtered_items:
            self.selected = (self.selected - 1) % len(self.filtered_items)
            self._sync()

    def action_next(self) -> None:
        if self.filtered_items:
            self.selected = (self.selected + 1) % len(self.filtered_items)
            self._sync()

    def action_select(self) -> None:
        if not self.filtered_items:
            self.query_one("#resume-session-footer", Static).update("No matching conversation. Edit the filter or press Esc.")
            return
        self.dismiss(self.filtered_items[self.selected].value)

    def _sync(self) -> None:
        colors = palette_for(self.app.state)  # type: ignore[attr-defined]
        body = Text()
        for index, item in enumerate(self.filtered_items):
            if index:
                body.append("\n")
            selected = index == self.selected
            body.append("❯ " if selected else "  ", style=colors.accent if selected else colors.text)
            body.append(item.label, style="reverse" if selected else "")
            if item.detail:
                body.append(f"\n    {item.detail}", style=colors.text_dim)
        self.query_one("#resume-session-items", Static).update(body or Text("No conversations match this filter.", style=colors.text_dim))


class DiffScreen(Screen[None]):
    BINDINGS = [
        Binding("escape", "dismiss", "Close"),
        Binding("ctrl+e", "dismiss", "Close"),
        Binding("left", "previous_file", "Previous file"),
        Binding("right", "next_file", "Next file"),
        Binding("left_square_bracket", "previous_hunk", "Previous hunk"),
        Binding("right_square_bracket", "next_hunk", "Next hunk"),
        Binding("c", "copy_patch", "Copy patch"),
    ]

    def __init__(self, review: dict[str, Any], *, title: str = "Latest diff") -> None:
        super().__init__()
        self.review = review
        self.title_text = title
        self.parsed = DiffSet.from_payload(review)
        self.selected_file = 0
        self.selected_hunk = 0

    def compose(self) -> ComposeResult:
        yield Static("", id="diff-title", classes="screen-title")
        with Horizontal(id="diff-layout", classes="screen-body"):
            with VerticalScroll(id="diff-files-scroll"):
                yield Static("", id="diff-files")
            with VerticalScroll(id="diff-patch-scroll"):
                yield Static("", id="diff-patch", classes="diff-body")
        yield Static("", id="diff-footer", classes="screen-footer")

    def on_mount(self) -> None:
        self._sync()
        self._sync_responsive()

    def on_resize(self, _: events.Resize) -> None:
        self._sync_responsive()

    @property
    def current_file(self) -> DiffFile | None:
        if self.parsed is None or not self.parsed.files:
            return None
        return self.parsed.files[self.selected_file]

    def action_previous_file(self) -> None:
        self._select_file(self.selected_file - 1)

    def action_next_file(self) -> None:
        self._select_file(self.selected_file + 1)

    def action_previous_hunk(self) -> None:
        self._select_hunk(-1)

    def action_next_hunk(self) -> None:
        self._select_hunk(1)

    def action_copy_patch(self) -> None:
        patch = unified_file(self.current_file) if self.current_file is not None else str(self.review.get("diff") or "")
        copied = copy_to_system_clipboard(patch)
        self.query_one("#diff-footer", Static).update("Copied current patch" if copied else "Clipboard unavailable")

    def _select_file(self, index: int) -> None:
        if self.parsed is None or not self.parsed.files:
            return
        self.selected_file = max(0, min(index, len(self.parsed.files) - 1))
        self.selected_hunk = 0
        self._sync()

    def _select_hunk(self, delta: int) -> None:
        file = self.current_file
        if file is None or not file.hunks:
            return
        self.selected_hunk = (self.selected_hunk + delta) % len(file.hunks)
        self._sync()
        offset = sum(len(hunk.lines) + 1 for hunk in file.hunks[: self.selected_hunk])
        self.query_one("#diff-patch-scroll", VerticalScroll).scroll_to(y=offset, animate=False)

    def _sync(self) -> None:
        parsed = self.parsed
        colors = palette_for(self.app.state)  # type: ignore[attr-defined]
        title = Text(self.title_text, style=f"bold {colors.primary}")
        if parsed is not None:
            title.append(f"  {len(parsed.files)} files", style=colors.text_dim)
            title.append(f"  +{parsed.additions}", style=colors.success)
            title.append(f" -{parsed.deletions}", style=colors.error)
        self.query_one("#diff-title", Static).update(title)
        if parsed is None or not parsed.files:
            raw = str(self.review.get("diff") or self.review.get("patch") or "")
            files = self.review.get("changed_files") or []
            body = raw or ("No textual diff available.\n" + "\n".join(str(item) for item in files))
            self.query_one("#diff-files", Static).update("")
            self.query_one("#diff-patch", Static).update(Text(body, style=colors.text_dim))
            self.query_one("#diff-footer", Static).update(Text("Esc close  c copy", style=colors.text_dim))
            return
        files_text = Text()
        for index, file in enumerate(parsed.files):
            if index:
                files_text.append("\n")
            marker = {"added": "A", "deleted": "D", "modified": "M", "moved": "R"}[file.status]
            style = "reverse" if index == self.selected_file else ""
            files_text.append(f"{marker} {file.path}", style=style)
            files_text.append(f"  +{file.additions} -{file.deletions}", style=colors.text_dim)
        file = parsed.files[self.selected_file]
        self.query_one("#diff-files", Static).update(files_text)
        self.query_one("#diff-patch", Static).update(self._render_file(file))
        hunk_count = len(file.hunks)
        self.query_one("#diff-footer", Static).update(
            Text(
                f"{file.path}  hunk {self.selected_hunk + 1 if hunk_count else 0}/{hunk_count}  ←/→ files  [/] hunks  c copy  Esc close",
                style=colors.text_dim,
            )
        )

    def _render_file(self, file: DiffFile) -> Text:
        colors = palette_for(self.app.state)  # type: ignore[attr-defined]
        old_width = max(1, len(str(max((line.old_line or 0 for hunk in file.hunks for line in hunk.lines), default=0))))
        new_width = max(1, len(str(max((line.new_line or 0 for hunk in file.hunks for line in hunk.lines), default=0))))
        text = Text()
        if file.old_path and file.old_path != file.path:
            text.append(f"{file.old_path} -> {file.path}\n", style=f"bold {colors.accent}")
        for index, hunk in enumerate(file.hunks):
            style = f"bold {colors.accent} reverse" if index == self.selected_hunk else f"bold {colors.accent}"
            text.append(f"@@ -{hunk.old_start},{hunk.old_count} +{hunk.new_start},{hunk.new_count} @@\n", style=style)
            for line in hunk.lines:
                old = "" if line.old_line is None else str(line.old_line)
                new = "" if line.new_line is None else str(line.new_line)
                prefix = {"context": " ", "added": "+", "deleted": "-"}[line.kind]
                row_style = {"context": colors.text, "added": colors.success, "deleted": colors.error}[line.kind]
                text.append(f"{old:>{old_width}} {new:>{new_width}} {prefix} {line.text}\n", style=row_style)
                if line.no_newline:
                    text.append("     \\ No newline at end of file\n", style=colors.text_dim)
        if not file.hunks:
            text.append("File moved without content changes.\n", style=colors.text_dim)
        return text

    def _sync_responsive(self) -> None:
        try:
            files = self.query_one("#diff-files-scroll", VerticalScroll)
        except Exception:
            return
        files.display = self.size.width >= 60


class SubagentScreen(Screen[None]):
    BINDINGS = [Binding("escape", "dismiss", "Close"), Binding("ctrl+x", "dismiss", "Close")]

    def __init__(self, detail: SubagentDetail | dict[str, Any], transcript: str = "") -> None:
        super().__init__()
        if isinstance(detail, SubagentDetail):
            self.detail = detail
        else:
            agent = AgentViewState.from_payload(detail)
            self.detail = SubagentDetail(agent=agent, error="The subagent transcript is unavailable or malformed." if transcript else "")
        self.state = AppState(transcript=self.detail.transcript)
        self.state.workspace.agents[self.detail.agent.id] = self.detail.agent
        self.renderers = default_tool_renderers()

    def compose(self) -> ComposeResult:
        yield Static("", id="subagent-title", classes="screen-title")
        with VerticalScroll(id="subagent-scroll", classes="screen-body"):
            yield Static("", id="subagent-summary", classes="subagent-body")
            for entry_id in self.detail.transcript.visible_ids():
                if entry_is_hidden_by_group(self.state, entry_id):
                    continue
                yield TranscriptEntryWidget(self.state, entry_id, self.renderers)
            yield Static("", id="subagent-result", classes="subagent-body")
        yield Static("ctrl+x close  ↑/↓ scroll", classes="screen-footer")

    def on_mount(self) -> None:
        try:
            self.state.theme = self.app.state.theme  # type: ignore[attr-defined]
        except AttributeError:
            pass
        colors = palette_for(self.state)
        agent = self.detail.agent
        title = Text(f"Agent {agent.name}", style=f"bold {colors.primary}")
        title.append(f" · {agent.phase}", style=_agent_phase_style(agent.phase, colors))
        stats = _agent_stats(agent)
        if stats:
            title.append(f" · {stats}", style=colors.text_dim)
        self.query_one("#subagent-title", Static).update(title)
        self.query_one("#subagent-summary", Static).update(self._body())
        self.query_one("#subagent-result", Static).update(self._result_body())

    def _body(self) -> Text:
        colors = palette_for(self.state)
        agent = self.detail.agent
        text = Text()
        for label, value in (
            ("Task", agent.task),
            ("Current", agent.active_tool or agent.latest_activity),
            ("Transcript", agent.transcript_ref),
            ("Result", agent.result_ref),
        ):
            if value:
                text.append(f"{label}: ", style=f"bold {colors.text_dim}")
                text.append(f"{value}\n")
        if self.detail.error:
            text.append(f"\n{self.detail.error}\n", style=colors.error)
        if self.detail.transcript.order:
            text.append("\nTranscript", style=f"bold {colors.primary}")
        return text

    def _result_body(self) -> Text:
        colors = palette_for(self.state)
        result = self.detail.result
        if not result and not self.detail.agent.result and not self.detail.agent.error:
            return Text()
        text = Text("\nResult\n", style=f"bold {colors.primary}")
        headline = str(result.get("headline") or result.get("summary") or self.detail.agent.result or self.detail.agent.error)
        text.append(headline, style=colors.error if self.detail.agent.error else colors.text)
        termination_reason = str(result.get("termination_reason") or self.detail.agent.termination_reason)
        if termination_reason:
            text.append(f"\n\nTermination: {termination_reason}", style=colors.warning)
        for label, key in (("Findings", "findings"), ("Risks", "risks"), ("Open questions", "open_questions"), ("Failed sources", "failed_sources")):
            values = result.get(key)
            if isinstance(values, list) and values:
                text.append(f"\n\n{label}\n", style=f"bold {colors.text_dim}")
                for item in values[:8]:
                    text.append(f"- {item}\n", style=colors.text)
        attempts = result.get("provider_attempts")
        if isinstance(attempts, list) and attempts:
            text.append("\n\nProvider attempts\n", style=f"bold {colors.text_dim}")
            for attempt in attempts[:8]:
                if not isinstance(attempt, dict):
                    text.append(f"- {attempt}\n", style=colors.text)
                    continue
                provider = str(attempt.get("provider") or "provider")
                if attempt.get("ok"):
                    text.append(f"- {provider}: succeeded\n", style=colors.text)
                    continue
                reason = str(attempt.get("error_type") or attempt.get("message") or "failed")
                text.append(f"- {provider}: {reason}\n", style=colors.text)
        return text


def _agent_stats(agent: AgentViewState) -> str:
    parts = []
    if agent.tool_count:
        parts.append(f"{agent.tool_count} tools")
    if agent.duration_ms:
        seconds = agent.duration_ms // 1000
        parts.append(f"{seconds}s" if seconds < 60 else f"{seconds // 60}m{seconds % 60}s")
    if agent.tokens:
        parts.append(str(agent.tokens) if agent.tokens < 1024 else f"{agent.tokens / 1024:.1f}k tokens")
    return " · ".join(parts)


def _agent_phase_style(phase: str, colors) -> str:
    if phase in {"failed", "cancelled"}:
        return colors.error
    if phase in {"blocked", "paused", "waiting_permission"}:
        return colors.warning
    if phase == "completed":
        return colors.success
    return colors.primary

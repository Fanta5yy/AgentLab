"""Focused diff and subagent detail screens."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.screen import Screen
from textual.widgets import Input, Static

from agentlab.core.diff import DiffFile, DiffSet, unified_file
from agentlab.core.git_diff import GitDiffFile, GitDiffService, GitDiffSnapshot
from agentlab.session_runtime import RewindCandidate, RunDiffSummary, SessionRuntime
from agentlab.tui.clipboard import copy_to_system_clipboard
from agentlab.tui.components import TranscriptEntryWidget
from agentlab.tui.diff_render import DiffRenderOptions, render_file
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


@dataclass(frozen=True, slots=True)
class _DiffSource:
    key: str
    label: str
    kind: str
    prompt: str = ""
    summary: RunDiffSummary | None = None


class DiffScreen(Screen[None]):
    """Claude Code-style source/file/detail diff reviewer.

    A fixed structured review is used for sandbox and rewind screens. The
    normal Ctrl+E entry point supplies a workspace and session, producing the
    read-only ``Current`` Git source plus lazy transaction-run sources.
    """

    BINDINGS = [
        Binding("escape", "escape", "Back", priority=True),
        Binding("ctrl+e", "close", "Close", priority=True),
        Binding("left", "left", "Back", priority=True),
        Binding("right", "next_source", "Next source", priority=True),
        Binding("up", "previous_file", "Previous", show=False, priority=True),
        Binding("down", "next_file", "Next", show=False, priority=True),
        Binding("enter", "open_file", "Open", priority=True),
        Binding("c", "copy_patch", "Copy", priority=True),
    ]

    def __init__(
        self,
        review: dict[str, Any] | None = None,
        *,
        title: str = "Diff review",
        cwd: Path | None = None,
        session: SessionRuntime | None = None,
    ) -> None:
        super().__init__()
        self.review = dict(review or {})
        self.title_text = title
        self.fixed_review = DiffSet.from_payload(self.review) if review is not None else None
        self.git = GitDiffService(cwd) if cwd is not None and review is None else None
        self.session = session if review is None else None
        self.sources: list[_DiffSource] = []
        self.source_index = 0
        self.selected_file = 0
        self.detail = False
        self._git_snapshot: GitDiffSnapshot | None = None
        self._run_reviews: dict[str, DiffSet | None] = {}
        self._run_errors: dict[str, str] = {}
        self._git_details: dict[str, tuple[GitDiffFile, DiffFile | None, str]] = {}

    def compose(self) -> ComposeResult:
        yield Static("", id="diff-title", classes="screen-title")
        with VerticalScroll(id="diff-scroll", classes="screen-body"):
            yield Static("", id="diff-content", classes="diff-body")
        yield Static("", id="diff-footer", classes="screen-footer")

    def on_mount(self) -> None:
        self._build_sources()
        self._ensure_source_loaded()
        self._sync()

    def on_resize(self, _: events.Resize) -> None:
        self._sync()

    @property
    def current_source(self) -> _DiffSource:
        return self.sources[self.source_index]

    @property
    def current_file(self) -> DiffFile | None:
        if self.current_source.kind == "current":
            files = self._source_files()
            if not files or self.selected_file >= len(files):
                return None
            item = files[self.selected_file]
            detail = self._git_details.get(item.path) if isinstance(item, GitDiffFile) else None
            return detail[1] if detail is not None else None
        files = self._structured_files()
        if not files or self.selected_file >= len(files):
            return None
        return files[self.selected_file]

    def action_escape(self) -> None:
        if self.detail:
            self.detail = False
            self._sync()
            return
        self.dismiss()

    def action_close(self) -> None:
        self.dismiss()

    def action_left(self) -> None:
        if self.detail:
            self.detail = False
            self._sync()
            return
        self._switch_source(self.source_index - 1)

    def action_next_source(self) -> None:
        if not self.detail:
            self._switch_source(self.source_index + 1)

    def action_previous_file(self) -> None:
        self._select_file(self.selected_file - 1)

    def action_next_file(self) -> None:
        self._select_file(self.selected_file + 1)

    def action_open_file(self) -> None:
        if not self._source_files():
            return
        self._ensure_detail_loaded()
        self.detail = True
        self._sync()

    def action_copy_patch(self) -> None:
        file = self.current_file
        if file is not None:
            patch = unified_file(file)
        else:
            patch = str(self.review.get("diff") or self.review.get("patch") or "")
        copied = copy_to_system_clipboard(patch)
        self.query_one("#diff-footer", Static).update(Text("Copied current patch" if copied else "Clipboard unavailable", style=palette_for(self.app.state).text_dim))  # type: ignore[attr-defined]

    def _build_sources(self) -> None:
        if self.fixed_review is not None or self.review:
            self.sources = [_DiffSource("fixed", self.title_text, "fixed")]
            return
        self.sources = [_DiffSource("current", "Current", "current")]
        if self.session is not None:
            for index, summary in enumerate(self.session.list_run_diff_summaries(), start=1):
                self.sources.append(_DiffSource(summary.run_id, f"T{index}", "run", _prompt_preview(summary.prompt), summary))

    def _switch_source(self, index: int) -> None:
        if not self.sources:
            return
        self.source_index = index % len(self.sources)
        self.selected_file = 0
        self.detail = False
        self._ensure_source_loaded()
        self._sync()

    def _select_file(self, index: int) -> None:
        files = self._source_files()
        if not files:
            return
        self.selected_file = index % len(files)
        self._sync()

    def _ensure_source_loaded(self) -> None:
        source = self.current_source
        if source.kind == "current" and self._git_snapshot is None and self.git is not None:
            self._git_snapshot = self.git.snapshot()
        elif source.kind == "run" and source.key not in self._run_reviews and self.session is not None:
            review = self.session.run_diff(source.key)
            self._run_reviews[source.key] = DiffSet.from_payload(review) if review is not None else None
            if review is None:
                self._run_errors[source.key] = "The run no longer has an applied transaction diff."

    def _ensure_detail_loaded(self) -> None:
        source = self.current_source
        if source.kind != "current" or self.git is None:
            return
        files = self._source_files()
        if not files:
            return
        item = files[self.selected_file]
        if not isinstance(item, GitDiffFile) or item.path in self._git_details:
            return
        self._git_details[item.path] = self.git.file_diff(item)

    def _source_files(self) -> tuple[DiffFile | GitDiffFile, ...]:
        source = self.current_source
        if source.kind == "fixed":
            return self.fixed_review.files if self.fixed_review is not None else ()
        if source.kind == "current":
            return self._git_snapshot.files if self._git_snapshot is not None else ()
        review = self._run_reviews.get(source.key)
        return review.files if review is not None else ()

    def _structured_files(self) -> tuple[DiffFile, ...]:
        source = self.current_source
        if source.kind == "current":
            files = self._source_files()
            if not files:
                return ()
            item = files[self.selected_file]
            if not isinstance(item, GitDiffFile):
                return ()
            detail = self._git_details.get(item.path)
            return (detail[1],) if detail is not None and detail[1] is not None else ()
        review = self.fixed_review if source.kind == "fixed" else self._run_reviews.get(source.key)
        return review.files if review is not None else ()

    def _sync(self) -> None:
        colors = palette_for(self.app.state)  # type: ignore[attr-defined]
        title = Text(self.title_text, style=f"bold {colors.primary}")
        source = self.current_source
        if self.git is not None:
            title.append(f"  {source.label}", style=colors.accent)
        count, additions, deletions = self._stats()
        if count is not None:
            title.append(f"  {count} files", style=colors.text_dim)
            title.append(f"  +{additions}", style=colors.success)
            title.append(f" -{deletions}", style=colors.error)
        self.query_one("#diff-title", Static).update(title)
        self.query_one("#diff-content", Static).update(self._render_detail() if self.detail else self._render_list())
        footer = self._footer_text()
        self.query_one("#diff-footer", Static).update(Text(footer, style=colors.text_dim))

    def _stats(self) -> tuple[int | None, int, int]:
        source = self.current_source
        if source.kind == "current":
            if self._git_snapshot is None or self._git_snapshot.error:
                return None, 0, 0
            return self._git_snapshot.total_files, self._git_snapshot.additions, self._git_snapshot.deletions
        if source.kind == "run" and source.summary is not None:
            return source.summary.changed_files, source.summary.additions, source.summary.deletions
        review = self.fixed_review
        if review is not None:
            return len(review.files), review.additions, review.deletions
        return None, 0, 0

    def _render_list(self):
        colors = palette_for(self.app.state)  # type: ignore[attr-defined]
        body = Text()
        if len(self.sources) > 1:
            for index, source in enumerate(self.sources):
                if index:
                    body.append("  ")
                active = index == self.source_index
                body.append(source.label, style="reverse" if active else colors.text_dim)
                if source.prompt:
                    body.append(f" {source.prompt}", style=colors.text_muted)
            body.append("\n\n")
        message = self._source_message()
        if message:
            body.append(message, style=colors.text_dim)
            return body
        files = self._source_files()
        if not files:
            raw = str(self.review.get("diff") or self.review.get("patch") or "")
            return Text(raw or "No changed files.", style=colors.text_dim)
        start = max(0, min(self.selected_file - 2, len(files) - 5))
        end = min(len(files), start + 5)
        if start:
            body.append(f"... {start} files above ...\n", style=colors.text_muted)
        for index in range(start, end):
            if index > start:
                body.append("\n")
            file = files[index]
            selected = index == self.selected_file
            marker = _file_marker(file)
            body.append("❯ " if selected else "  ", style=colors.accent if selected else colors.text_dim)
            body.append(f"{marker} {_file_path(file)}", style="reverse" if selected else colors.text)
            body.append(f"  +{file.additions} -{file.deletions}", style=colors.text_dim)
            reason = _file_reason(file)
            if reason:
                body.append(f"  {reason}", style=colors.warning)
        if end < len(files):
            body.append(f"\n... {len(files) - end} files below ...", style=colors.text_muted)
        return body

    def _render_detail(self):
        colors = palette_for(self.app.state)  # type: ignore[attr-defined]
        files = self._source_files()
        if not files:
            return Text(self._source_message() or "No textual diff available.", style=colors.text_dim)
        item = files[self.selected_file]
        if isinstance(item, GitDiffFile):
            detail = self._git_details.get(item.path)
            if detail is None:
                return Text("Loading file diff...", style=colors.text_dim)
            resolved, file, message = detail
            if file is None:
                return Text(message or _file_reason(resolved) or "No textual diff available.", style=colors.text_dim)
            item = file
            suffix = "\n\nDiff truncated to 400 rows." if resolved.is_truncated else ""
        else:
            suffix = ""
        rows = render_file(
            item,
            colors,
            DiffRenderOptions(
                width=max(12, (self.size.width or self.app.size.width) - 2),
                syntax_highlighting=self.app.state.theme.syntax_highlighting,  # type: ignore[attr-defined]
                max_rows=400,
            ),
        )
        if suffix:
            rows.append(Text(suffix, style=colors.text_dim))
        from rich.console import Group

        return Group(*rows)

    def _source_message(self) -> str:
        source = self.current_source
        if source.kind == "current":
            if self._git_snapshot is None:
                return "Git snapshot is unavailable."
            if self._git_snapshot.error:
                return self._git_snapshot.error
            if self._git_snapshot.too_many_files:
                return f"{self._git_snapshot.total_files} changed files exceed the 500-file review limit. Only totals are shown."
        elif source.kind == "run":
            return self._run_errors.get(source.key, "")
        elif self.fixed_review is not None and self.fixed_review.error:
            return self.fixed_review.error
        return ""

    def _footer_text(self) -> str:
        if self.detail:
            return "←/Esc list  c copy  Ctrl+E close"
        source_hint = "←/→ source  " if len(self.sources) > 1 else ""
        return source_hint + "↑/↓ file  Enter detail  Esc close"


def _file_marker(file: DiffFile | GitDiffFile) -> str:
    if isinstance(file, GitDiffFile) and file.is_untracked:
        return "?"
    status = file.status
    return {"added": "A", "deleted": "D", "moved": "R", "untracked": "?"}.get(status, "M")


def _file_path(file: DiffFile | GitDiffFile) -> str:
    if file.old_path and file.old_path != file.path:
        return f"{file.old_path} -> {file.path}"
    return file.path


def _file_reason(file: DiffFile | GitDiffFile) -> str:
    if not isinstance(file, GitDiffFile):
        return ""
    if file.is_untracked:
        return "untracked"
    if file.is_binary:
        return "binary"
    if file.is_large:
        return "over 1 MiB"
    if file.is_truncated:
        return "truncated"
    return ""


def _prompt_preview(value: str) -> str:
    normalized = " ".join(value.split()) or "(no prompt recorded)"
    return normalized if len(normalized) <= 56 else normalized[:53].rstrip() + "..."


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

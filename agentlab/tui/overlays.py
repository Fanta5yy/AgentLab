"""Claude Code-style inline secondary panes for the Textual application.

The app owns effects and navigation callbacks.  This module only keeps the
ephemeral view state needed to render an inline pane and turn local input into
messages for the app.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from rich.console import Group
from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.widgets import Input, Static

from agentlab.session.models import RewindCandidate, RunDiffSummary
from agentlab.session.session import SessionRuntime
from agentlab.tui.clipboard import copy_to_system_clipboard
from agentlab.tui.diff_render import DiffRenderOptions, render_file
from agentlab.tui.palette import palette_for
from agentlab.tui.state import ThemeName
from agentlab.workspace.diff import DiffFile, DiffSet, build_file_diff, unified_file
from agentlab.workspace.git_diff import GitDiffFile, GitDiffService, GitDiffSnapshot

if TYPE_CHECKING:
    from agentlab.tui.app import AgentLabApp


@dataclass(frozen=True, slots=True)
class CommandPanelItem:
    """Data-only option supplied by slash-command handlers."""

    label: str
    value: str = ""
    detail: str = ""
    disabled: bool = False
    group: str = ""
    source_label: str = ""


@dataclass(frozen=True, slots=True)
class HistorySearchResult:
    text: str
    execute: bool = False


@dataclass(slots=True)
class OverlayRoute:
    """One level in the inline overlay stack."""

    kind: str
    title: str
    items: list[CommandPanelItem] = field(default_factory=list)
    footer: str = ""
    entries: list[Any] = field(default_factory=list)
    candidates: list[RewindCandidate] = field(default_factory=list)
    callback: Callable[[str], Any] | None = None
    data: dict[str, Any] = field(default_factory=dict)
    selected: int = 0
    filter_text: str = ""
    notice: str = ""


@dataclass(frozen=True, slots=True)
class ComposerSnapshot:
    text: str
    cursor_offset: int
    mode: str
    completion_items: tuple[dict[str, Any], ...]
    completion_index: int


@dataclass(frozen=True, slots=True)
class _DiffSource:
    key: str
    label: str
    kind: str
    prompt: str = ""
    summary: RunDiffSummary | None = None


class InlineDiff:
    """State and rendering for the diff pane, independent of a Textual Screen."""

    def __init__(
        self,
        review: dict[str, Any] | None = None,
        *,
        title: str = "Diff review",
        cwd: Path | None = None,
        session: SessionRuntime | None = None,
        continue_label: str = "",
    ) -> None:
        self.review = dict(review or {})
        self.title = title
        self.fixed_review = DiffSet.from_payload(self.review) if review is not None else None
        self.git = GitDiffService(cwd) if cwd is not None and review is None else None
        self.session = session if review is None else None
        self.continue_label = continue_label
        self.sources: list[_DiffSource] = []
        self.source_index = 0
        self.selected_file = 0
        self.detail = False
        self._git_snapshot: GitDiffSnapshot | None = None
        self._run_reviews: dict[str, DiffSet | None] = {}
        self._run_errors: dict[str, str] = {}
        self._git_details: dict[str, tuple[GitDiffFile, DiffFile | None, str]] = {}
        self._build_sources()
        self._ensure_source_loaded()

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

    def previous_source(self) -> None:
        if self.detail:
            self.detail = False
            return
        self._switch_source(self.source_index - 1)

    def next_source(self) -> None:
        if not self.detail:
            self._switch_source(self.source_index + 1)

    def previous_file(self) -> None:
        self._select_file(self.selected_file - 1)

    def next_file(self) -> None:
        self._select_file(self.selected_file + 1)

    def open_file(self) -> None:
        if not self._source_files():
            return
        self._ensure_detail_loaded()
        self.detail = True

    def close_detail(self) -> bool:
        if not self.detail:
            return False
        self.detail = False
        return True

    def copy_patch(self) -> bool:
        file = self.current_file
        patch = unified_file(file) if file is not None else str(self.review.get("diff") or self.review.get("patch") or "")
        return copy_to_system_clipboard(patch)

    def render(self, app: "AgentLabApp", width: int) -> tuple[Text, Any, str]:
        colors = palette_for(app.state)
        title = Text(self.title, style=f"bold {colors.primary}")
        source = self.current_source
        if self.git is not None:
            title.append(f"  {source.label}", style=colors.accent)
        count, additions, deletions = self._stats()
        if count is not None:
            title.append(f"  {count} files", style=colors.text_dim)
            title.append(f"  +{additions}", style=colors.success)
            title.append(f" -{deletions}", style=colors.error)
        body = self._render_detail(app, width) if self.detail else self._render_list(app)
        if self.detail:
            footer = "Left/Esc list · c copy · Ctrl+E close"
        else:
            source_hint = "Left/Right source · " if len(self.sources) > 1 else ""
            footer = source_hint + "Up/Down file · Enter view · Esc close"
        if self.continue_label and not self.detail:
            footer += f" · a {self.continue_label}"
        return title, body, footer

    def _build_sources(self) -> None:
        if self.fixed_review is not None or self.review:
            self.sources = [_DiffSource("fixed", self.title, "fixed")]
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

    def _select_file(self, index: int) -> None:
        files = self._source_files()
        if files:
            self.selected_file = index % len(files)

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
        if self.current_source.kind != "current" or self.git is None:
            return
        files = self._source_files()
        if not files:
            return
        item = files[self.selected_file]
        if isinstance(item, GitDiffFile) and item.path not in self._git_details:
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
            detail = self._git_details.get(item.path) if isinstance(item, GitDiffFile) else None
            return (detail[1],) if detail is not None and detail[1] is not None else ()
        review = self.fixed_review if source.kind == "fixed" else self._run_reviews.get(source.key)
        return review.files if review is not None else ()

    def _stats(self) -> tuple[int | None, int, int]:
        source = self.current_source
        if source.kind == "current":
            if self._git_snapshot is None or self._git_snapshot.error:
                return None, 0, 0
            return self._git_snapshot.total_files, self._git_snapshot.additions, self._git_snapshot.deletions
        if source.kind == "run" and source.summary is not None:
            return source.summary.changed_files, source.summary.additions, source.summary.deletions
        if self.fixed_review is not None:
            return len(self.fixed_review.files), self.fixed_review.additions, self.fixed_review.deletions
        return None, 0, 0

    def _render_list(self, app: "AgentLabApp") -> Text:
        colors = palette_for(app.state)
        body = Text()
        if len(self.sources) > 1:
            for index, source in enumerate(self.sources):
                if index:
                    body.append("  ")
                active = index == self.source_index
                body.append(source.label, style=f"bold {colors.accent}" if active else colors.text_dim)
                if source.prompt and active:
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
            body.append("› " if selected else "  ", style=colors.accent if selected else colors.text_dim)
            body.append(f"{_file_marker(file)} {_file_path(file)}", style=f"bold {colors.text}" if selected else colors.text)
            body.append(f"  +{file.additions} -{file.deletions}", style=colors.text_dim)
            reason = _file_reason(file)
            if reason:
                body.append(f"  {reason}", style=colors.warning)
        if end < len(files):
            body.append(f"\n... {len(files) - end} files below ...", style=colors.text_muted)
        return body

    def _render_detail(self, app: "AgentLabApp", width: int) -> Any:
        colors = palette_for(app.state)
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
            DiffRenderOptions(width=max(12, width - 4), syntax_highlighting=app.state.theme.syntax_highlighting, max_rows=400),
        )
        if suffix:
            rows.append(Text(suffix, style=colors.text_dim))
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


class SecondaryOverlayHost(Vertical):
    """A stacked, inline command pane anchored in the application's lower flow."""

    can_focus = True

    class Selected(Message):
        def __init__(self, route: OverlayRoute, value: str) -> None:
            super().__init__()
            self.route = route
            self.value = value

    class Closed(Message):
        def __init__(self, root: OverlayRoute, *, cancelled: bool) -> None:
            super().__init__()
            self.root = root
            self.cancelled = cancelled

    class HistorySelected(Message):
        def __init__(self, result: HistorySearchResult | None) -> None:
            super().__init__()
            self.result = result

    class BtwQuestion(Message):
        def __init__(self, question: str) -> None:
            super().__init__()
            self.question = question

    class BtwCancelled(Message):
        pass

    class SecretSubmitted(Message):
        def __init__(self, route: OverlayRoute, value: str) -> None:
            super().__init__()
            self.route = route
            self.value = value

    class ThemeFocused(Message):
        def __init__(self, name: ThemeName) -> None:
            super().__init__()
            self.name = name

    class ThemeSelected(Message):
        def __init__(self, name: ThemeName) -> None:
            super().__init__()
            self.name = name

    class ThemeSyntaxToggle(Message):
        pass

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(id="secondary-overlay", **kwargs)
        self.routes: list[OverlayRoute] = []
        self._row_offsets: list[tuple[int, int]] = []
        self.display = False

    def compose(self) -> ComposeResult:
        yield Static("", id="secondary-overlay-divider")
        yield Static("", id="secondary-overlay-title")
        yield Static("", id="secondary-overlay-description")
        with Horizontal(id="secondary-overlay-filter-row"):
            yield Static("Filter:", id="secondary-overlay-filter-label")
            yield Input(placeholder="", id="secondary-overlay-filter")
        with VerticalScroll(id="secondary-overlay-scroll"):
            yield Static("", id="secondary-overlay-body")
        yield Input(placeholder="Ask a side question", password=False, id="secondary-overlay-question")
        yield Static("", id="secondary-overlay-footer")

    @property
    def active(self) -> bool:
        return bool(self.routes)

    @property
    def current(self) -> OverlayRoute | None:
        return self.routes[-1] if self.routes else None

    @property
    def depth(self) -> int:
        return len(self.routes)

    def open(self, route: OverlayRoute) -> None:
        self.routes.append(route)
        if route.kind in {"selector", "resume", "theme", "model_picker"}:
            self._skip_disabled(route, 1)
        self.display = True
        self._sync()
        self.call_after_refresh(self._focus_active_route)

    def close_all(self, *, cancelled: bool) -> None:
        if not self.routes:
            return
        root = self.routes[0]
        self.routes.clear()
        self.display = False
        self.post_message(self.Closed(root, cancelled=cancelled))

    def dismiss_current(self) -> None:
        """Return from a nested pane without cancelling its root picker."""

        if len(self.routes) <= 1:
            self.close_all(cancelled=True)
            return
        self.routes.pop()
        self._sync()
        self.call_after_refresh(self._focus_active_route)

    def _focus_active_route(self) -> None:
        route = self.current
        if route is not None and route.kind in {"btw", "secret", "model_picker"}:
            if route.kind == "model_picker":
                self.query_one("#secondary-overlay-filter", Input).focus()
            else:
                self.query_one("#secondary-overlay-question", Input).focus()
        else:
            self.focus()

    def cancel_current_request(self) -> bool:
        """Consume Ctrl+C only for overlays that have a local cancellation."""

        route = self.current
        if route is None:
            return False
        if route.kind == "history":
            self.post_message(self.HistorySelected(None))
            self.close_all(cancelled=True)
            return True
        if route.kind == "btw" and route.data.get("busy"):
            self.post_message(self.BtwCancelled())
            return True
        return False

    async def on_key(self, event: events.Key) -> None:
        """Handle pane navigation before a hidden Composer can consume it.

        Textual dispatches key events from the focused widget up through its
        parents.  The host is intentionally focusable while a pane is active,
        and the filter/question inputs are children of the host, so handling
        the event here gives every inline route the same priority without
        changing the application's global bindings.
        """

        if await self.handle_key(event):
            event.stop()
            event.prevent_default()

    def refresh_view(self) -> None:
        if self.active:
            self._sync()

    async def handle_key(self, event: events.Key) -> bool:
        route = self.current
        if route is None:
            return False
        key = event.key
        if key in self._keys("overlay_cancel", ("escape",)):
            if route.kind == "history":
                self._select_history(execute=False)
            elif route.kind == "btw" and route.data.get("busy"):
                self.post_message(self.BtwCancelled())
            elif route.kind == "diff" and self._diff(route).close_detail():
                self._sync()
            elif len(self.routes) > 1:
                self.dismiss_current()
            else:
                self.close_all(cancelled=True)
            return True
        if key == "ctrl+c" and self.cancel_current_request():
            return True
        if route.kind == "theme" and key == "ctrl+t":
            self.post_message(self.ThemeSyntaxToggle())
            return True
        if route.kind == "model_picker" and key == "alt+f":
            item = self._selected_item(route)
            if item is not None and not item.disabled:
                self.post_message(self.Selected(route, f"__toggle_favorite__:{item.value}"))
            return True
        if route.kind == "diff":
            diff = self._diff(route)
            if key in self._keys("overlay_back", ("left",)):
                diff.previous_source(); self._sync(); return True
            if key == "right":
                diff.next_source(); self._sync(); return True
            if key in self._keys("overlay_previous", ("up", "ctrl+p")):
                diff.previous_file(); self._sync(); return True
            if key in self._keys("overlay_next", ("down", "ctrl+n")):
                diff.next_file(); self._sync(); return True
            if key in self._keys("overlay_accept", ("enter",)):
                diff.open_file(); self._sync(); return True
            if key == "c":
                route.notice = "Copied current patch" if diff.copy_patch() else "Clipboard unavailable"
                self._sync(); return True
            if key == "a" and diff.continue_label and not diff.detail:
                self.post_message(self.Selected(route, "continue"))
                return True
            return False
        if key in self._keys("overlay_previous", ("up", "ctrl+p")):
            self._move(-1)
            return True
        if key in self._keys("overlay_next", ("down", "ctrl+n")):
            self._move(1)
            return True
        if route.kind == "history" and key == "ctrl+r":
            self._move(1)
            return True
        if route.kind == "history" and key == "tab":
            self._select_history(execute=False)
            return True
        if key in self._keys("overlay_accept", ("enter",)):
            if route.kind == "history":
                self._select_history(execute=True)
            elif route.kind in {"btw", "secret"}:
                if route.kind == "secret":
                    value = self.query_one("#secondary-overlay-question", Input).value.strip()
                    if value:
                        self.post_message(self.SecretSubmitted(route, value))
                else:
                    self._submit_btw()
            elif route.kind == "theme":
                item = self._selected_item(route)
                if item is not None:
                    self.post_message(self.ThemeSelected(ThemeName(item.value)))
            else:
                self._select_item(route)
            return True
        if route.kind in {"selector", "resume", "history"} and not self._filter_visible() and event.character and event.character.isprintable():
            self.query_one("#secondary-overlay-filter-row", Horizontal).display = True
            field = self.query_one("#secondary-overlay-filter", Input)
            field.value = event.character
            field.focus()
            return True
        return False

    def on_input_changed(self, event: Input.Changed) -> None:
        route = self.current
        if route is None:
            return
        if event.input.id == "secondary-overlay-filter":
            route.filter_text = event.value
            route.selected = 0
            if route.kind in {"selector", "resume", "theme", "model_picker"}:
                self._skip_disabled(route, 1)
            self._sync()

    def on_click(self, event: events.Click) -> None:
        route = self.current
        body = self.query_one("#secondary-overlay-body", Static)
        if route is None or not body.region.contains(event.screen_x, event.screen_y):
            return
        relative = event.screen_y - body.region.y
        for start, index in self._row_offsets:
            if relative >= start:
                route.selected = index
        self._sync()
        if route.kind in {"selector", "resume", "rewind", "rewind_confirm", "theme"}:
            self._select_item(route)
        event.stop()

    def _move(self, delta: int) -> None:
        route = self.current
        if route is None:
            return
        count = self._entry_count(route)
        if not count:
            return
        route.selected = (route.selected + delta) % count
        if route.kind in {"selector", "resume", "theme", "model_picker"}:
            self._skip_disabled(route, delta)
        if route.kind == "theme":
            item = self._selected_item(route)
            if item is not None:
                self.post_message(self.ThemeFocused(ThemeName(item.value)))
        self._sync()

    def _skip_disabled(self, route: OverlayRoute, delta: int) -> None:
        items = self._filtered_items(route)
        if not items or not all(item.disabled for item in items):
            for _ in range(len(items)):
                if not items[route.selected].disabled:
                    return
                route.selected = (route.selected + delta) % len(items)

    def _select_item(self, route: OverlayRoute) -> None:
        if route.kind == "rewind":
            if route.candidates:
                candidate = route.candidates[route.selected]
                if candidate.checkpoint_id:
                    self.post_message(self.Selected(route, candidate.checkpoint_id))
                else:
                    self.close_all(cancelled=False)
            return
        item = self._selected_item(route)
        if item is None:
            route.notice = "No matching entries."
            self._sync()
            return
        if item.disabled:
            route.notice = item.detail or "This choice is unavailable."
            self._sync()
            return
        self.post_message(self.Selected(route, item.value))

    def _select_history(self, *, execute: bool) -> None:
        route = self.current
        if route is None:
            return
        entries = self._filtered_entries(route)
        result = HistorySearchResult(entries[route.selected].text, execute=execute) if entries else None
        self.post_message(self.HistorySelected(result))
        self.close_all(cancelled=result is None)

    def _submit_btw(self) -> None:
        route = self.current
        if route is None or route.data.get("busy"):
            return
        field = self.query_one("#secondary-overlay-question", Input)
        question = field.value.strip()
        if question:
            self.post_message(self.BtwQuestion(question))

    def begin_btw(self, question: str) -> None:
        route = self.current
        if route is None or route.kind != "btw":
            return
        route.data.setdefault("turns", []).append(("You", question))
        route.data["partial"] = ""
        route.data["busy"] = True
        self.query_one("#secondary-overlay-question", Input).value = ""
        self._sync()

    def append_btw_delta(self, text: str) -> None:
        route = self.current
        if route is not None and route.kind == "btw":
            route.data["partial"] = str(route.data.get("partial") or "") + text
            self._sync()

    def finish_btw(self, *, error: str = "") -> None:
        route = self.current
        if route is None or route.kind != "btw":
            return
        partial = str(route.data.get("partial") or "")
        if partial or error:
            route.data.setdefault("turns", []).append(("AgentLab", partial or error))
        route.data["partial"] = ""
        route.data["busy"] = False
        self._sync()
        self.call_after_refresh(lambda: self.query_one("#secondary-overlay-question", Input).focus())

    def btw_turns(self) -> list[tuple[str, str]]:
        route = self.current
        if route is None or route.kind != "btw":
            return []
        return [("user" if role == "You" else "assistant", content) for role, content in route.data.get("turns", [])]

    def _sync(self) -> None:
        route = self.current
        if route is None or not self.is_mounted:
            return
        app = self.app
        colors = palette_for(app.state)  # type: ignore[attr-defined]
        width = max(1, self.size.width or app.size.width)
        self.query_one("#secondary-overlay-divider", Static).update(Text("─" * width, style=colors.primary))
        title, body, footer = self._render_route(route, width)
        self.query_one("#secondary-overlay-title", Static).update(title)
        description = str(route.data.get("description") or "")
        description_widget = self.query_one("#secondary-overlay-description", Static)
        description_widget.display = bool(description)
        description_widget.update(
            Text(description, style=colors.text if route.kind in {"rewind", "rewind_confirm"} else colors.text_dim)
        )
        filter_row = self.query_one("#secondary-overlay-filter-row", Horizontal)
        filter_row.display = route.kind == "model_picker" or (route.kind in {"selector", "resume", "history"} and bool(route.filter_text))
        filter_field = self.query_one("#secondary-overlay-filter", Input)
        filter_field.placeholder = str(route.data.get("filter_placeholder") or "")
        if filter_field.value != route.filter_text:
            filter_field.value = route.filter_text
        question_field = self.query_one("#secondary-overlay-question", Input)
        question_field.display = route.kind in {"btw", "secret"}
        question_field.password = False
        question_field.placeholder = str(route.data.get("placeholder") or f"{str(route.data.get('provider_id') or 'API').title()} API key") if route.kind == "secret" else "Ask a side question"
        self.query_one("#secondary-overlay-body", Static).update(body)
        message = route.notice or footer
        if route.notice:
            footer_style = colors.warning
        elif route.kind in {"rewind", "rewind_confirm"}:
            footer_style = f"italic {colors.text_dim}"
        else:
            footer_style = colors.text_dim
        self.query_one("#secondary-overlay-footer", Static).update(Text(message, style=footer_style))
        self._scroll_selected()

    def _render_route(self, route: OverlayRoute, width: int) -> tuple[Text, Any, str]:
        colors = palette_for(self.app.state)  # type: ignore[attr-defined]
        if route.kind == "diff":
            return self._diff(route).render(self.app, width)  # type: ignore[arg-type]
        title = Text(route.title, style=f"bold {colors.primary}")
        if route.kind in {"selector", "resume", "theme", "model_picker"}:
            footer = "Alt+F favorite · Up/Down select · Enter select · Esc close" if route.kind == "model_picker" else route.footer or "Type to filter · Enter select · Esc close"
            return title, self._render_items(route, width), footer
        if route.kind == "history":
            return title, self._render_history(route, width), "Ctrl+R next · Tab/Esc load · Enter run · Ctrl+C cancel"
        if route.kind == "rewind":
            return title, self._render_rewind(route, width), "Enter to continue · Esc to exit"
        if route.kind == "rewind_confirm":
            return title, self._render_rewind_confirm(route, width), "Up/Down select · Enter continue · Esc back"
        if route.kind == "help":
            return title, self._render_help(route), "Esc close"
        if route.kind == "btw":
            return title, self._render_btw(route), "Enter ask · Esc close · Ctrl+C cancel request"
        if route.kind == "secret":
            field = str(route.data.get("field") or "api_key")
            body = "API key is shown while you type and stored locally with restricted permissions." if field == "api_key" else "Enter the provider value exactly as supplied."
            return title, Text(body), "Enter save · Esc cancel"
        return title, Text("Unknown overlay", style=colors.error), "Esc close"

    def _render_items(self, route: OverlayRoute, width: int) -> Any:
        colors = palette_for(self.app.state)  # type: ignore[attr-defined]
        body = Text()
        self._row_offsets = []
        items = self._filtered_items(route)
        last_group = ""
        for index, item in enumerate(items):
            show_group = bool(item.group) and not (route.kind == "model_picker" and route.filter_text)
            if index or (show_group and body.plain):
                body.append("\n")
            if show_group and item.group != last_group:
                body.append(item.group, style=f"bold {colors.primary}")
                body.append("\n")
                last_group = item.group
            self._row_offsets.append((body.plain.count("\n"), index))
            selected = index == route.selected
            marker = "› " if selected and not item.disabled else "  "
            label_style = colors.text_dim if item.disabled else (f"bold {colors.accent}" if selected else colors.text)
            label = _display_item_label(item, available=max(1, width - len(marker) - 2))
            body.append(marker + label, style=label_style)
            if item.detail and route.kind == "theme":
                detail = item.detail if width >= 86 else _truncate(item.detail, max(12, width - len(item.label) - 8))
                body.append(" · " + detail, style=colors.text_dim)
            elif item.detail and width >= 58:
                body.append("\n    " + item.detail, style=colors.text_dim)
        if not body.plain:
            body.append("No matching entries.", style=colors.text_dim)
        if route.kind == "theme":
            preview = self._theme_preview(colors, width)
            return Group(body, Text(), preview)
        return body

    def _render_history(self, route: OverlayRoute, width: int) -> Text:
        colors = palette_for(self.app.state)  # type: ignore[attr-defined]
        entries = self._filtered_entries(route)
        body = Text()
        self._row_offsets = []
        for index, entry in enumerate(entries[:8]):
            if index:
                body.append("\n")
            self._row_offsets.append((body.plain.count("\n"), index))
            value = " ".join(entry.text.splitlines()) or "(empty)"
            if len(value) > max(16, width - 4):
                value = value[: max(13, width - 7)].rstrip() + "..."
            selected = index == route.selected
            body.append("› " if selected else "  ", style=colors.accent if selected else colors.text_dim)
            body.append(value, style=f"bold {colors.accent}" if selected else colors.text)
        return body or Text("No matching history.", style=colors.text_dim)

    def _render_rewind(self, route: OverlayRoute, width: int) -> Text:
        colors = palette_for(self.app.state)  # type: ignore[attr-defined]
        body = Text()
        self._row_offsets = []
        candidates = route.candidates
        start = max(0, min(route.selected - 3, max(0, len(candidates) - 7)))
        end = min(len(candidates), start + 7)
        if start:
            body.append(f"↑ {start} more above\n", style=colors.text_muted)
        for index in range(start, end):
            candidate = candidates[index]
            self._row_offsets.append((body.plain.count("\n"), index))
            selected = index == route.selected
            if not candidate.checkpoint_id:
                body.append("❯ " if selected else "  ", style=f"bold {colors.accent}" if selected else colors.text_dim)
                body.append("(current)", style=f"italic {colors.primary}" if selected else f"italic {colors.text_dim}")
                if index != end - 1:
                    body.append("\n")
                continue
            prompt = " ".join(candidate.prompt.split()) or "((empty message))"
            if len(prompt) > max(20, width - 6):
                prompt = prompt[: max(17, width - 9)].rstrip() + "..."
            body.append("❯ " if selected else "  ", style=f"bold {colors.accent}" if selected else colors.text_dim)
            body.append(prompt, style=f"bold {colors.primary}" if selected else colors.text)
            detail = f"{candidate.changed_files} files changed  +{candidate.additions} -{candidate.deletions}"
            if not candidate.has_code_changes:
                detail = "No code changes"
            elif candidate.binary_files:
                detail += f"  {candidate.binary_files} binary"
            body.append("\n    " + detail, style=colors.text_dim)
            if index != end - 1:
                body.append("\n")
        if end < len(candidates):
            body.append(f"\n↓ {len(candidates) - end} more below", style=colors.text_muted)
        return body or Text("No messages can be rewound in this session.", style=colors.text_dim)

    def _render_rewind_confirm(self, route: OverlayRoute, width: int) -> Text:
        colors = palette_for(self.app.state)  # type: ignore[attr-defined]
        candidate = route.data.get("candidate")
        if not isinstance(candidate, RewindCandidate):
            return Text("Message not found.", style=colors.error)
        body = Text("Confirm you want to restore ", style=colors.text)
        if not candidate.has_code_changes:
            body.append("the conversation ", style=colors.text)
        body.append("to the point before you sent this message:\n", style=colors.text)
        prompt = " ".join(candidate.prompt.split()) or "((empty message))"
        lines = _rewind_prompt_lines(prompt, max(16, width - 6), max_lines=3)
        for index, line in enumerate(lines):
            body.append("│ ", style=colors.text_dim)
            body.append(line, style=colors.text)
            if index != len(lines) - 1:
                body.append("\n", style=colors.text)
        if candidate.created_at:
            body.append("\n", style=colors.text)
            body.append("│ ", style=colors.text_dim)
            body.append(f"({_relative_time(candidate.created_at)})", style=colors.text_dim)
        body.append("\n")
        self._row_offsets = []
        for index, item in enumerate(route.items):
            if index:
                body.append("\n")
            self._row_offsets.append((body.plain.count("\n"), index))
            selected = index == route.selected
            body.append("❯ " if selected else "  ", style=f"bold {colors.accent}" if selected else colors.text_dim)
            body.append(item.label, style=f"bold {colors.accent}" if selected else colors.text)
        selected_item = self._selected_item(route)
        if selected_item is not None:
            # A single description line keeps the pane inside the overlay's
            # visible height so the message box is not scrolled away.
            body.append("\n\n", style=colors.text)
            body.append(" ".join(_rewind_option_description(selected_item.value, candidate).splitlines()), style=colors.text_dim)
        if candidate.has_code_changes:
            body.append("\n", style=colors.text)
            body.append("⚠ Rewinding does not affect files edited manually or via bash.", style=colors.warning)
        if route.notice:
            body.append("\n\n", style=colors.text)
            body.append(route.notice, style=colors.error)
        return body

    def _render_help(self, route: OverlayRoute) -> Text:
        colors = palette_for(self.app.state)  # type: ignore[attr-defined]
        labels = {
            "submit": "Submit", "newline": "New line", "accept_completion": "Accept completion",
            "history_previous": "Previous history", "history_next": "Next history", "history_search": "Search history",
            "stash": "Stash draft", "external_editor": "External editor", "undo": "Undo", "dismiss": "Dismiss",
            "help": "Shortcut help", "overlay_previous": "Overlay previous", "overlay_next": "Overlay next",
            "overlay_accept": "Overlay select", "overlay_cancel": "Overlay close",
        }
        body = Text()
        for action, keys in route.data.get("bindings", {}).items():
            if not keys:
                continue
            if body:
                body.append("\n")
            body.append(" / ".join(keys).ljust(26), style=f"bold {colors.primary}")
            body.append(labels.get(action, action.replace("_", " ")), style=colors.text)
        return body

    def _render_btw(self, route: OverlayRoute) -> Text:
        colors = palette_for(self.app.state)  # type: ignore[attr-defined]
        body = Text()
        for role, content in route.data.get("turns", []):
            if body:
                body.append("\n\n")
            body.append(role + "\n", style=f"bold {colors.primary}" if role == "You" else f"bold {colors.accent}")
            body.append(content, style=colors.text)
        partial = str(route.data.get("partial") or "")
        if partial:
            if body:
                body.append("\n\n")
            body.append("AgentLab\n", style=f"bold {colors.accent}")
            body.append(partial, style=colors.text)
        return body or Text("Ask without changing the main conversation.", style=colors.text_dim)

    def _theme_preview(self, colors: Any, width: int) -> Group:
        preview = build_file_diff(
            path="demo.py",
            before="def greet():\n    print('Hello, world')\n",
            after="def greet():\n    print('Hello, AgentLab')\n",
            context_lines=1,
        )
        rows = render_file(
            preview,
            colors,
            DiffRenderOptions(width=max(20, width - 4), syntax_highlighting=self.app.state.theme.syntax_highlighting, max_rows=3),  # type: ignore[attr-defined]
        )
        label = "Syntax highlighting on" if self.app.state.theme.syntax_highlighting else "Syntax highlighting off"  # type: ignore[attr-defined]
        return Group(Text("-" * max(1, width - 4), style=colors.text_muted), *rows, Text(f"{label} (Ctrl+T toggle)", style=colors.text_dim))

    def _filtered_items(self, route: OverlayRoute) -> list[CommandPanelItem]:
        query = route.filter_text.casefold().strip()
        if route.kind == "model_picker" and not query:
            raw_empty = route.data.get("empty_items")
            return list(raw_empty) if isinstance(raw_empty, list) else []
        if not query:
            return route.items
        items = [item for item in route.items if query in f"{item.label} {item.value} {item.detail}".casefold()]
        if route.kind == "model_picker":
            return sorted(
                items,
                key=lambda item: (
                    0 if item.label.casefold().startswith(query) else 1,
                    0 if query in item.label.casefold() else 1,
                    item.label.casefold(),
                ),
            )
        return items

    def _filtered_entries(self, route: OverlayRoute) -> list[Any]:
        query = route.filter_text.casefold()
        return [entry for entry in route.entries if query in entry.text.casefold()]

    def _selected_item(self, route: OverlayRoute) -> CommandPanelItem | None:
        items = self._filtered_items(route)
        return items[min(route.selected, len(items) - 1)] if items else None

    def _entry_count(self, route: OverlayRoute) -> int:
        if route.kind == "rewind":
            return len(route.candidates)
        if route.kind == "history":
            return len(self._filtered_entries(route))
        return len(self._filtered_items(route))

    def _filter_visible(self) -> bool:
        return self.query_one("#secondary-overlay-filter-row", Horizontal).display

    def _keys(self, action: str, fallback: tuple[str, ...]) -> tuple[str, ...]:
        config = getattr(self.app, "tui_config", None)
        if config is None:
            return fallback
        return tuple(config.effective_keybindings().get(action, fallback))

    def _diff(self, route: OverlayRoute) -> InlineDiff:
        return route.data["diff"]

    def _scroll_selected(self) -> None:
        if not self._row_offsets:
            return
        route = self.current
        if route is None:
            return
        target = next((line for line, index in self._row_offsets if index == route.selected), 0)
        self.query_one("#secondary-overlay-scroll", VerticalScroll).scroll_to(y=max(0, target - 2), animate=False)


def _file_marker(file: DiffFile | GitDiffFile) -> str:
    if isinstance(file, GitDiffFile) and file.is_untracked:
        return "?"
    return {"added": "A", "deleted": "D", "moved": "R", "untracked": "?"}.get(file.status, "M")


def _file_path(file: DiffFile | GitDiffFile) -> str:
    return f"{file.old_path} -> {file.path}" if file.old_path and file.old_path != file.path else file.path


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


def _display_item_label(item: CommandPanelItem, *, available: int) -> str:
    """Keep a model connection source visible even in a narrow terminal."""

    if not item.source_label or len(item.label) <= available:
        return _truncate(item.label, available)
    separator = " · "
    source_budget = min(len(item.source_label), max(8, available // 2))
    source = _truncate(item.source_label, source_budget)
    model_budget = max(1, available - len(separator) - len(source))
    model = _truncate(item.label.split(separator, 1)[0], model_budget)
    return f"{model}{separator}{source}"


def _truncate(value: str, width: int) -> str:
    if len(value) <= width:
        return value
    if width <= 3:
        return value[: max(0, width)]
    return value[: width - 3].rstrip() + "..."


def _relative_time(iso: str, *, now: datetime | None = None) -> str:
    """Format an ISO timestamp as Claude Code-style relative time."""
    try:
        parsed = datetime.fromisoformat(str(iso).replace("Z", "+00:00"))
    except ValueError:
        return str(iso)[:19].replace("T", " ")
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    reference = now or datetime.now(timezone.utc)
    seconds = int((reference - parsed).total_seconds())
    if seconds < 60:
        return "just now"
    minutes = seconds // 60
    if minutes < 60:
        return f"{minutes} minute{'s' if minutes != 1 else ''} ago"
    hours = minutes // 60
    if hours < 24:
        return f"{hours} hour{'s' if hours != 1 else ''} ago"
    days = hours // 24
    if days < 7:
        return f"{days} day{'s' if days != 1 else ''} ago"
    return str(parsed.date())


def _rewind_prompt_lines(prompt: str, width: int, *, max_lines: int = 3) -> list[str]:
    """Wrap a rewind prompt into at most ``max_lines`` left-bordered box lines."""
    words = prompt.split()
    if not words:
        return ["((empty message))"]
    lines: list[str] = []
    current = ""
    for word in words:
        fragment = f"{current} {word}".strip()
        if len(fragment) <= width:
            current = fragment
            continue
        if current:
            lines.append(current)
            current = word
        else:  # a single word wider than the box
            lines.append(_truncate(word, width))
            current = ""
        if len(lines) >= max_lines:
            break
    if current and len(lines) < max_lines:
        lines.append(current)
    if len(lines) == max_lines and lines and len(lines[-1]) > width - 3:
        lines[-1] = _truncate(lines[-1], width)
    return lines or [_truncate(prompt, width)]


def _rewind_option_description(option: str, candidate: RewindCandidate) -> str:
    if option == "summarize":
        return "Messages after this point will be summarized."
    if option in {"both", "conversation"}:
        conversation = "The conversation will be forked."
    else:
        conversation = "The conversation will be unchanged."
    if option in {"both", "code"}:
        files = candidate.changed_files
        code = f"The code will be restored in {files} file{'s' if files != 1 else ''} (+{candidate.additions} -{candidate.deletions})."
    elif option != "summarize":
        code = "The code will be unchanged."
    else:
        code = ""
    return "\n".join(part for part in (conversation, code) if part)

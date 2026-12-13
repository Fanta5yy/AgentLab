"""Message list, tool output and compaction dividers."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from math import exp
from time import monotonic
from typing import Any

from rich import box
from rich.cells import cell_len
from rich.console import Group
from rich.padding import Padding
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from textual import events
from textual.containers import VerticalScroll
from textual.message import Message
from textual.widgets import Static

from agentlab.tui.diff_render import EXPANDED_ROWS, INLINE_ROWS, DiffRenderOptions, render_diff_set
from agentlab.tui.markdown import ThemedMarkdown, unwrap_markdown_document
from agentlab.tui.palette import SemanticPalette, palette_for
from agentlab.tui.renderers import ToolRendererRegistry, default_tool_renderers
from agentlab.tui.state import (
    COMPACTION_COMPLETION_SECONDS,
    AppState,
    CompactionProgressState,
    TranscriptEntry,
    TranscriptKind,
    TranscriptState,
)
from agentlab.tui.widgets.activity import _activity_summary_text, _format_duration, _format_tokens
from agentlab.tui.widgets.common import _one_line
from agentlab.workspace.diff import DiffSet

STRUCTURED_DIFF_TOOLS = frozenset(
    {"Write", "Edit", "NotebookEdit", "write_file", "edit_file", "apply_patch", "sandbox_apply"}
)


class TranscriptEntryWidget(Static):
    class Toggled(Message):
        def __init__(self, entry_id: str) -> None:
            super().__init__()
            self.entry_id = entry_id

    def __init__(
        self,
        state: AppState,
        entry_id: str,
        renderers: ToolRendererRegistry,
        *,
        transcript: TranscriptState | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__("", id=_widget_id(entry_id), classes="transcript-entry", **kwargs)
        self.state = state
        self.transcript = transcript or state.transcript
        self.entry_id = entry_id
        self.renderers = renderers
        self.rendered_revision = -1

    def on_mount(self) -> None:
        self.refresh_entry(force=True)
        self.set_interval(0.08, self._refresh_compaction_presentation)

    def on_resize(self, _: events.Resize) -> None:
        entry = self.transcript.entries.get(self.entry_id)
        # The first mount can render before Textual knows the column width.
        # Recompute width-dependent summaries once layout (or a resize) lands.
        if entry is not None and (
            entry.id == "welcome" or entry.tool_name == "Agent" or _structured_diff(entry) is not None
        ):
            self.refresh_entry(force=True)

    def _refresh_compaction_presentation(self) -> None:
        entry = self.transcript.entries.get(self.entry_id)
        if entry is None or entry.kind != TranscriptKind.COMPACTION:
            return
        progress = _live_compaction_for_entry(self.state, entry)
        if progress is None:
            return
        now = monotonic()
        if progress.phase == "completing" and now >= progress.completion_visible_until and entry.status != "running":
            self.state.live.compaction = None
            if self.state.live.phase == "compacting":
                self.state.live.visible = False
                self.state.live.phase = "idle"
                self.state.live.label = ""
            entry.streaming = False
            entry.touch()
            self.refresh_entry(force=True)
            return
        self.refresh_entry(force=True)

    async def on_click(self) -> None:
        entry = self.transcript.entries[self.entry_id]
        if entry.kind == TranscriptKind.COMPACTION and _live_compaction_for_entry(self.state, entry) is not None:
            return
        if entry.kind in {
            TranscriptKind.TOOL,
            TranscriptKind.ACTIVITY_GROUP,
            TranscriptKind.THINKING,
            TranscriptKind.COMPACTION,
            TranscriptKind.STEP_SUMMARY,
        }:
            self.post_message(self.Toggled(self.entry_id))

    def refresh_entry(self, *, force: bool = False) -> None:
        entry = self.transcript.entries[self.entry_id]
        if not force and self.rendered_revision == entry.revision:
            return
        self.rendered_revision = entry.revision
        expanded = entry.expanded and entry.kind in {
            TranscriptKind.THINKING,
            TranscriptKind.TOOL,
            TranscriptKind.ACTIVITY_GROUP,
            TranscriptKind.COMPACTION,
        }
        self.set_classes(
            f"transcript-entry entry-{entry.kind.value} status-{_css_name(entry.status)}"
            + (" details-expanded" if expanded else "")
        )
        self._sync_surface(entry, expanded=expanded)
        self.update(self._render_entry(entry))

    def _sync_surface(self, entry: TranscriptEntry, *, expanded: bool) -> None:
        """Apply role-specific surfaces without making presentation state durable."""

        colors = palette_for(self.state)
        if entry.kind == TranscriptKind.USER:
            self.styles.background = colors.user_surface
        elif expanded:
            self.styles.background = colors.execution_surface
        else:
            self.styles.background = colors.background

    def _render_entry(self, entry: TranscriptEntry):
        colors = palette_for(self.state)
        if entry.id == "welcome":
            return self._render_welcome(entry)
        if entry.kind == TranscriptKind.USER:
            return _role_grid("›", Text(entry.content, style=f"bold {colors.role_user}"), marker_style=colors.role_user)
        if entry.kind == TranscriptKind.ASSISTANT:
            content = (
                ThemedMarkdown(entry.content, colors) if entry.content else Text("Responding...", style=colors.text_dim)
            )
            return _role_grid("●", content, marker_style=colors.text)
        if entry.kind == TranscriptKind.THINKING:
            return self._render_thinking(entry)
        if entry.kind == TranscriptKind.TOOL:
            return self._render_tool(entry)
        if entry.kind == TranscriptKind.ACTIVITY_GROUP:
            return self._render_activity_group(entry)
        if entry.kind == TranscriptKind.STEP_SUMMARY:
            marker = "▾" if entry.expanded else "…"
            return Text(f"{marker} {entry.content}", style=colors.text_dim)
        if entry.kind == TranscriptKind.PLAN:
            text = Text(f"● Current plan · {entry.title}\n", style=f"bold {colors.primary}")
            text.append(entry.content, style=colors.text)
            return text
        if entry.kind == TranscriptKind.COMPACTION:
            return self._render_compaction(entry)
        if entry.kind == TranscriptKind.SUBAGENT:
            return Text(entry.content, style=colors.primary)
        if entry.kind == TranscriptKind.STATUS:
            failed = entry.status in {"error", "failed"}
            marker = "✗ " if failed else ""
            title = f"{entry.title} · " if entry.title else ""
            return Text(marker + title + entry.content, style=colors.error if failed else colors.text_dim)
        title = f"{entry.title} · " if entry.title else ""
        return Text(title + entry.content, style=colors.text_dim)

    def _render_welcome(self, entry: TranscriptEntry):
        colors = palette_for(self.state)
        meta = entry.metadata
        # Small terminals keep the lower chrome usable instead of showing the
        # full two-column launch panel.
        viewport = self.app.size
        if viewport.width < 48 or viewport.height < 18:
            text = Text("Welcome to AgentLab!\n", style=f"bold {colors.primary}")
            text.append("Type /help for help.\n", style=colors.text_dim)
            text.append(f"Model: {meta.get('model') or self.state.footer.model}\n")
            text.append(f"Directory: {meta.get('cwd') or self.state.footer.cwd}", style=colors.text_dim)
            return text
        model = str(meta.get("model") or self.state.footer.model or "-")
        cwd = str(meta.get("cwd") or self.state.footer.cwd or "-")
        session_id = str(meta.get("session_id") or self.state.footer.session_id or "-")
        version = str(meta.get("version") or self.state.footer.version or "-")
        mode = self.state.footer.mode or "default"
        mcp = str(meta.get("mcp_summary") or self.state.footer.mcp_summary)
        left_width = min(32, max(24, viewport.width // 3))

        left = Text(justify="center")
        left.append("Welcome back!\n\n", style=f"bold {colors.text}")
        mascot = "   ▄████▄   \n  █ ●  ● █  \n  █   ▾  █  \n  ████████  \n   ▀█  █▀   \n   ▄█  █▄   \n\n"
        left.append(mascot, style=f"bold {colors.primary}")
        left.append(f"{model}\n", style=colors.text_dim)
        left.append(f"{mode} mode\n", style=colors.text_dim)
        left.append(f"{_one_line(cwd, left_width - 2)}\n", style=colors.text_dim)
        left.append(f"session {session_id[:12]}  v{version}", style=colors.text_muted)
        if mcp:
            left.append(f"\nMCP: {_one_line(mcp, left_width - 5)}", style=colors.text_muted)

        right = Text()
        right.append("Tips for getting started\n", style=f"bold {colors.primary}")
        right.append("Run /init to create project instructions.\n", style=colors.text)
        right.append("Use @path to add workspace files.\n", style=colors.text)
        right.append("Use /plan before requesting edits.\n", style=colors.text)
        right.append("\nMore controls\n", style=f"bold {colors.primary}")
        right.append("! runs a shell command.\n", style=colors.text)
        right.append("Shift+Tab changes permission mode.\n", style=colors.text)
        right.append("Ctrl+O details; Ctrl+E diff.\n", style=colors.text)
        right.append("/tasks and /agents show work.\n", style=colors.text)
        right.append("/compact summarizes context.\n", style=colors.text)
        right.append("Ready\n", style=f"bold {colors.primary}")
        right.append("Describe a task, or type / for commands.", style=colors.text_dim)

        body = Table.grid(expand=True, padding=(0, 1))
        body.add_column(width=left_width, justify="center", no_wrap=True)
        body.add_column(width=1, justify="center", no_wrap=True)
        body.add_column(ratio=1)
        body.add_row(left, Text("│", style=colors.border), right)
        title = Text(" AgentLab ", style=f"bold {colors.primary}")
        title.append(f"v{version}", style=colors.text_muted)
        return Panel(
            body,
            box=box.ROUNDED,
            border_style=colors.primary,
            title=title,
            title_align="left",
            padding=(1, 1),
            expand=True,
        )

    def _render_thinking(self, entry: TranscriptEntry):
        colors = palette_for(self.state)
        text = Text()
        if entry.streaming:
            # 静态「∴ Thinking」：动画只属于左下角活动行，避免 transcript 与
            # 活动行两处动态内容相邻造成「重复像 bug」的观感。前缀与结束态一致。
            text.append("∴ Thinking", style=f"italic {colors.text_dim}")
            if entry.content:
                text.append(" · ctrl+o to expand", style=colors.text_muted)
            return text

        text.append("∴ ", style=colors.text_dim)
        if entry.duration_ms is None:
            text.append("Thought", style=f"italic {colors.text_dim}")
        else:
            seconds = max(1, (entry.duration_ms + 999) // 1000)
            text.append(f"Thought for {seconds}s", style=f"italic {colors.text_dim}")
        if entry.expanded and entry.content:
            return Group(text, Padding(ThemedMarkdown(entry.content, colors), (0, 0, 0, 2)))
        if entry.content:
            text.append(" · ctrl+o to expand", style=colors.text_muted)
        return text

    def _render_tool(self, entry: TranscriptEntry):
        presentation = self.renderers.render(entry, self.state)
        colors = palette_for(self.state)
        tone = _tone_color(self.state, presentation.tone)
        heading = Text()
        heading.append(f"{presentation.marker} ", style=tone)
        heading.append(presentation.display_name, style=f"bold {tone}")

        # A tool name is the stable anchor of the row. Reserve it first, then
        # independently bound input and result text so a narrow terminal never
        # lets the result chip push the title into an incoherent wrapped row.
        line_width = max(24, (self.size.width - 4) if self.size.width else 180)
        if entry.tool_name == "Agent":
            agent = self.state.workspace.agents.get(str(entry.metadata.get("agent_id") or ""))
            if agent is not None and agent.phase in {"queued", "running", "waiting_permission"}:
                # Keep the task and live counters readable on separate lines.
                # Once finished the row uses the compact tool summary above.
                line_width = 180
        remaining = max(0, line_width - len(presentation.display_name) - 3)
        input_summary = presentation.input_summary
        result_summary = presentation.result_summary
        if input_summary and result_summary and remaining >= 16:
            result_budget = min(len(result_summary), max(8, remaining // 3))
            input_budget = max(8, remaining - result_budget - 6)
            input_summary = _one_line(input_summary, input_budget)
            result_summary = _one_line(result_summary, result_budget)
        elif input_summary:
            input_summary = _one_line(input_summary, max(8, remaining - 3))
            result_summary = ""
        elif result_summary:
            result_summary = _one_line(result_summary, max(8, remaining - 3))

        if input_summary:
            heading.append(f" ({input_summary})", style=colors.text_dim)
        if result_summary:
            heading.append(f" · {result_summary}", style=colors.text_dim)
        review = _structured_diff(entry)
        if review is not None:
            width = max(12, (self.size.width or 180) - 2)
            diff = render_diff_set(
                review,
                colors,
                DiffRenderOptions(
                    width=width,
                    syntax_highlighting=self.state.theme.syntax_highlighting,
                    max_rows=EXPANDED_ROWS if entry.expanded else INLINE_ROWS,
                    show_file_headers=len(review.files) > 1,
                ),
            )
            return Group(heading, _execution_rail(diff, colors))
        preview = list(presentation.preview_lines)
        if entry.tool_name == "Agent" and str(entry.metadata.get("agent_id") or ""):
            preview = preview[:2]
            while len(preview) < 2:
                preview.append("")
        # Unmounted reducer/widget tests have no active Textual app; mounted
        # entries use their live width while the fallback remains bounded.
        detail_width = max(16, (self.size.width - 4) if self.size.width else 180)
        if not preview:
            return heading
        lines = [Text(_one_line(line, detail_width), style=colors.text_dim) for line in preview]
        return Group(heading, _execution_rail(Group(*lines), colors))

    def _render_activity_group(self, entry: TranscriptEntry) -> Text:
        colors = palette_for(self.state)
        summary = entry.activity
        if summary is None:
            return Text("● Activity", style=colors.text_dim)

        if entry.expanded:
            return self._render_expanded_activity_group(entry)

        summary.advance_hint(now=monotonic())
        active = entry.streaming
        failed = summary.failed_count
        cancelled = summary.cancelled_count
        marker = "⠋" if active else "✗" if entry.status == "error" else "⊘" if entry.status == "cancelled" else "●"
        tone = colors.text if active else colors.error if entry.status in {"error", "cancelled"} else colors.success
        text = Text(f"{marker} ", style=tone)
        text.append(
            _activity_summary_text(summary, active=active), style=f"bold {colors.primary if not failed else tone}"
        )
        # Keep the live operation on a small indented line under the stable
        # aggregate. Finished groups stay compact; details remain available
        # through the existing click and global Ctrl+O affordances.
        live_hint = summary.latest_hint
        if active and live_hint:
            text.append("...", style=colors.text_dim)
        if active and summary.shell_started_at is not None:
            elapsed_ms = int((monotonic() - summary.shell_started_at) * 1000)
            if elapsed_ms >= 2000:
                text.append(f" · {_format_duration(elapsed_ms)}", style=colors.text_dim)
        if failed:
            text.append(f" · {failed} failed", style=colors.error)
        if cancelled:
            text.append(f" · {cancelled} cancelled", style=colors.warning)
        if active and live_hint:
            text.append("\n  ⎿ ", style=colors.execution_gutter)
            text.append(_one_line(live_hint, 140), style=colors.text_dim)
        return text

    def _render_expanded_activity_group(self, entry: TranscriptEntry):
        """Match Claude Code's verbose flow: a dim thought, then tool rows."""

        colors = palette_for(self.state)
        members = [
            self.transcript.entries[item_id] for item_id in entry.member_ids if item_id in self.transcript.entries
        ]
        latest_thinking = next(
            (
                member
                for member in reversed(members)
                if member.kind == TranscriptKind.THINKING and member.content.strip()
            ),
            None,
        )
        renderables: list[Any] = []
        if latest_thinking is not None:
            heading = Text("∴ Thinking", style=f"italic {colors.text_dim}")
            renderables.append(Group(heading, Padding(ThemedMarkdown(latest_thinking.content, colors), (0, 0, 0, 4))))

        for member in members:
            if member.kind != TranscriptKind.TOOL:
                continue
            detail = self._render_tool(replace(member, expanded=True))
            renderables.append(Padding(detail, (1 if renderables else 0, 0, 0, 0)))

        return Group(*renderables) if renderables else Text("No execution details", style=colors.text_dim)

    def _render_compaction(self, entry: TranscriptEntry):
        """Render a compact boundary as a full-width transcript divider."""

        colors = palette_for(self.state)
        # Expanded entries add one cell of horizontal padding on each side.
        # Textual applies the class after this render pass, so content_size can
        # still be the collapsed width here; account for that directly.
        outer_width = self.size.width or self.app.size.width
        padding_width = 2 if entry.expanded else 0
        width = max(1, min(self.content_size.width or outer_width, outer_width - padding_width))
        progress = _live_compaction_for_entry(self.state, entry)
        if progress is not None:
            return _render_compaction_progress_divider(progress, width=width, colors=colors)

        metadata = entry.metadata
        direction = str(metadata.get("direction") or "full")
        legacy_microcompact = entry.title == "Legacy microcompact (audit)"
        label = "Legacy microcompact (audit only)" if legacy_microcompact else "Compacted"
        if not legacy_microcompact and direction == "from":
            label += " from here"
        elif not legacy_microcompact and direction == "up_to":
            label += " up to here"
        heading = _render_compaction_complete_divider(label, metadata, width=width, colors=colors)
        if not entry.expanded:
            return heading

        summary: Any | None = None
        if entry.content:
            markup = unwrap_markdown_document(entry.content)
            summary = Group(
                _execution_rail(Text("Summary", style=f"bold {colors.primary}"), colors),
                Padding(ThemedMarkdown(markup, colors), (0, 0, 0, 4)),
            )
        else:
            summary = _execution_rail(Text("No summary was recorded.", style=colors.text_dim), colors)

        messages = max(0, int(metadata.get("messages_summarized") or 0))
        before_tokens = max(0, int(metadata.get("before_tokens") or 0))
        after_tokens = max(0, int(metadata.get("after_tokens") or 0))
        duration_ms = max(0, int(metadata.get("duration_ms") or 0))
        tokens_freed = max(0, int(metadata.get("tokens_freed") or 0))
        stats: list[str] = []
        if duration_ms:
            stats.append(f"completed in {_format_duration(duration_ms)}")
        if messages:
            stats.append(f"{messages} messages summarized")
        if before_tokens or after_tokens:
            stats.append(f"context {_format_tokens(before_tokens)} -> {_format_tokens(after_tokens)} tokens")
        if tokens_freed:
            stats.append(f"freed {_format_tokens(tokens_freed)} tokens")
        detail: list[Any] = []
        if stats:
            detail.append(Text(" · ".join(stats), style=colors.text_dim))

        media_degraded = [str(item) for item in metadata.get("media_degraded", []) if item]
        if media_degraded:
            detail.append(Text("Media degraded: " + ", ".join(media_degraded), style=colors.warning))
        restore_warnings = [str(item) for item in metadata.get("restore_warnings", []) if item]
        if restore_warnings:
            detail.append(Text("Restore warning: " + "; ".join(restore_warnings), style=colors.warning))
        renderables: list[Any] = [heading, summary]
        if detail:
            renderables.append(_execution_rail(Group(*detail), colors))
        return Group(*renderables)


class TranscriptView(VerticalScroll):
    class LoadOlder(Message):
        pass

    def __init__(self, state: AppState, *, renderers: ToolRendererRegistry | None = None, **kwargs: Any) -> None:
        super().__init__(id="transcript", **kwargs)
        self.state = state
        self.renderers = renderers or default_tool_renderers()
        self.widgets: dict[str, TranscriptEntryWidget] = {}
        self._visible_order: list[str] = []
        self._transcript: TranscriptState | None = None
        self._sync_lock = asyncio.Lock()

    async def sync(self, *, follow: bool | None = None) -> None:
        async with self._sync_lock:
            update = asyncio.create_task(self._sync(follow=follow))
            try:
                await asyncio.shield(update)
            except asyncio.CancelledError:
                # A run interruption must finish pending DOM mutations before
                # releasing the lock, otherwise the cache retains unmounted
                # widgets and the next refresh cannot reorder them.
                await update
                raise

    async def _sync(self, *, follow: bool | None = None) -> None:
        transcript = self.state.displayed_transcript()
        if transcript is not self._transcript:
            for widget in self.widgets.values():
                await widget.remove()
            self.widgets.clear()
            self._visible_order.clear()
            self._transcript = transcript
        desired = [entry_id for entry_id in transcript.visible_ids()]
        desired_set = set(desired)
        for entry_id in list(self.widgets):
            if entry_id not in desired_set:
                await self.widgets.pop(entry_id).remove()
        for index, entry_id in enumerate(desired):
            widget = self.widgets.get(entry_id)
            if widget is None:
                widget = TranscriptEntryWidget(self.state, entry_id, self.renderers, transcript=transcript)
                self.widgets[entry_id] = widget
                before = next((self.widgets[item] for item in desired[index + 1 :] if item in self.widgets), None)
                await self.mount(widget, before=before)
            widget.state = self.state
            widget.transcript = transcript
            widget.refresh_entry()
        if desired != self._visible_order:
            for index, entry_id in enumerate(desired):
                widget = self.widgets[entry_id]
                if index < len(self.children) and self.children[index] is not widget:
                    self.move_child(widget, before=index)
            self._visible_order = desired
        should_follow = transcript.follow if follow is None else follow
        if should_follow:
            self.call_after_refresh(self.scroll_end, animate=False)

    async def on_mouse_scroll_up(self, _: events.MouseScrollUp) -> None:
        if self.scroll_y <= 0:
            self.post_message(self.LoadOlder())
        if self._transcript is not None:
            self._transcript.follow = False

    async def on_mouse_scroll_down(self, _: events.MouseScrollDown) -> None:
        if self.scroll_y >= self.max_scroll_y - 1:
            if self._transcript is not None:
                self._transcript.follow = True


def compact_progress_percent(elapsed_seconds: float) -> int:
    """Mirror Claude Code's asymptotic full-compact progress indicator."""

    seconds = max(0.0, elapsed_seconds)
    return min(95, round((1 - exp(-seconds / 90.0)) * 100))


def compact_progress_for_state(progress: CompactionProgressState, now: float) -> int:
    """Return local compact progress, including the terminal 100% animation."""

    if progress.phase != "completing":
        return compact_progress_percent(now - progress.started_at)
    elapsed = max(0.0, now - progress.completion_started_at)
    ratio = min(1.0, elapsed / COMPACTION_COMPLETION_SECONDS)
    return min(100, round(progress.completion_from_percent + (100 - progress.completion_from_percent) * ratio))


def _live_compaction_for_entry(state: AppState, entry: TranscriptEntry) -> CompactionProgressState | None:
    progress = state.live.compaction
    if progress is None:
        return None
    compaction_id = str(entry.metadata.get("compaction_id") or entry.id.removeprefix("compaction:"))
    return progress if compaction_id == progress.compaction_id else None


def _render_compaction_progress_divider(
    progress: CompactionProgressState,
    *,
    width: int,
    colors: SemanticPalette,
) -> Text:
    percent = compact_progress_for_state(progress, monotonic())
    label = Text()
    phase_label = "Restoring context" if progress.phase == "restoring" else "Compacting conversation"
    label.append(phase_label, style=f"bold {colors.primary}")
    label.append(f" · {percent}%", style=colors.accent)
    usage = _compact_progress_usage(progress, width)
    if usage:
        label.append(" · ", style=colors.text_dim)
        label.append(usage, style=colors.text_dim)
    return _compaction_divider(label, width=width, colors=colors, progress=percent / 100.0)


def _render_compaction_complete_divider(
    label: str,
    metadata: dict[str, Any],
    *,
    width: int,
    colors: SemanticPalette,
) -> Text:
    center = Text(label, style=f"bold {colors.primary}")
    usage = _compact_complete_usage(metadata, width)
    if usage:
        center.append(" · ", style=colors.text_dim)
        center.append(usage, style=colors.text_dim)
    return _compaction_divider(center, width=width, colors=colors)


def _compact_progress_usage(progress: CompactionProgressState, width: int) -> str:
    tokens = _format_tokens(progress.input_tokens)
    window = progress.effective_context_window_tokens
    if window <= 0 or width < 54:
        return "" if width < 40 else tokens
    percent = _compact_percent(progress.input_tokens, window)
    if width >= 88:
        return f"{tokens} / {_format_tokens(window)} ({percent}%)"
    return f"{tokens} ({percent}%)"


def _compact_complete_usage(metadata: dict[str, Any], width: int) -> str:
    before = max(0, int(metadata.get("active_tokens_before") or metadata.get("before_tokens") or 0))
    after = max(0, int(metadata.get("active_tokens_after") or metadata.get("after_tokens") or 0))
    window = max(0, int(metadata.get("effective_context_window_tokens") or 0))
    before_text = _format_tokens(before)
    after_text = _format_tokens(after)
    if window <= 0:
        return f"{before_text} → {after_text}"
    before_percent = _compact_percent(before, window)
    after_percent = _compact_percent(after, window)
    if width >= 98:
        return f"{before_text} / {_format_tokens(window)} ({before_percent}%) → {after_text} / {_format_tokens(window)} ({after_percent}%)"
    if width >= 58:
        return f"{before_text} ({before_percent}%) → {after_text} ({after_percent}%)"
    return f"{before_text}→{after_text} · {before_percent}%→{after_percent}%"


def _compact_percent(tokens: int, window: int) -> int:
    if window <= 0:
        return 0
    return min(100, round(max(0, tokens) / window * 100))


def _compaction_divider(
    center: Text,
    *,
    width: int,
    colors: SemanticPalette,
    progress: float | None = None,
) -> Text:
    width = max(1, width)
    if cell_len(center.plain) >= width - 4:
        compact = center.copy()
        compact.truncate(width, overflow="ellipsis")
        return compact

    rail = max(0, width - cell_len(center.plain))
    left = rail // 2
    right = rail - left
    result = Text()
    if progress is None:
        result.append("─" * left, style=colors.border)
    else:
        filled = round(rail * max(0.0, min(1.0, progress)))
        left_filled = min(left, filled)
        result.append("━" * left_filled, style=colors.primary)
        result.append("─" * (left - left_filled), style=colors.text_muted)
    result.append(center)
    if progress is None:
        result.append("─" * right, style=colors.border)
    else:
        filled = round(rail * max(0.0, min(1.0, progress)))
        right_filled = max(0, min(right, filled - left))
        result.append("━" * right_filled, style=colors.primary)
        result.append("─" * (right - right_filled), style=colors.text_muted)
    return result


def _role_grid(marker: str, content: Any, marker_style: str = "") -> Table:
    table = Table.grid(padding=0, expand=True)
    table.add_column(width=2, no_wrap=True)
    table.add_column(ratio=1)
    table.add_row(Text(f"{marker} ", style=marker_style), content)
    return table


def _execution_rail(content: Any, colors: SemanticPalette) -> Table:
    """Keep wrapped tool detail aligned under a Claude-style continuation rail."""

    table = Table.grid(padding=0, expand=True)
    table.add_column(width=4, no_wrap=True)
    table.add_column(ratio=1)
    table.add_row(Text("  ⎿ ", style=colors.execution_gutter), content)
    return table


def _tone_color(state: AppState, tone: str) -> str:
    colors = palette_for(state)
    return {"error": colors.error, "warning": colors.warning, "success": colors.success, "running": colors.text}.get(
        tone, colors.text_dim
    )


def _structured_diff(entry: TranscriptEntry) -> DiffSet | None:
    if entry.tool_name not in STRUCTURED_DIFF_TOOLS:
        return None
    payload = entry.metadata.get("diff_preview")
    return DiffSet.from_payload(payload) if isinstance(payload, dict) else None


def _widget_id(entry_id: str) -> str:
    return "entry-" + "".join(character if character.isalnum() or character in "_-" else "-" for character in entry_id)


def _css_name(value: str) -> str:
    return "".join(character if character.isalnum() or character in "_-" else "-" for character in value) or "none"

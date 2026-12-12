"""Kimi-style Textual widgets backed only by AppState."""

from __future__ import annotations

import asyncio
import json
from math import exp
from dataclasses import replace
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
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.widgets import Static, TextArea

from agentlab.core.diff import DiffSet
from agentlab.tui.decisions import DecisionKind, DecisionRequest
from agentlab.tui.config import DEFAULT_KEYBINDINGS
from agentlab.tui.diff_render import EXPANDED_ROWS, INLINE_ROWS, DiffRenderOptions, render_diff_set
from agentlab.tui.markdown import ThemedMarkdown, unwrap_markdown_document
from agentlab.tui.palette import SemanticPalette, palette_for
from agentlab.tui.renderers import ToolPresentation, ToolRendererRegistry, default_tool_renderers
from agentlab.tui.state import (
    ActivitySummary,
    IDLE_AGENTS_ROW,
    AgentViewState,
    AppState,
    COMPACTION_COMPLETION_SECONDS,
    CompactionProgressState,
    ComposerMode,
    TranscriptEntry,
    TranscriptKind,
    TranscriptState,
    VimMode,
)


# Claude Code 的 macOS spinner：正序+倒序 12 帧，120ms/帧。活动行统一用它，
# 不再按阶段区分 braille/工作帧 —— 一次会话只有一处动画（左下角活动行）。
CC_FRAMES = ("·", "✢", "✳", "✶", "✻", "✽", "✽", "✻", "✶", "✳", "✢", "·")
FOOTER_TIPS = (
    "shift+tab mode",
    "ctrl+o expand",
    "ctrl+s stash",
    "ctrl+g editor",
    "ctrl+r history",
    "? shortcuts",
)

STRUCTURED_DIFF_TOOLS = frozenset({"Write", "Edit", "NotebookEdit", "write_file", "edit_file", "apply_patch", "sandbox_apply"})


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
        if entry is not None and (entry.id == "welcome" or _structured_diff(entry) is not None):
            self.refresh_entry(force=True)

    def _refresh_compaction_presentation(self) -> None:
        entry = self.transcript.entries.get(self.entry_id)
        if entry is None or entry.kind != TranscriptKind.COMPACTION:
            return
        progress = _live_compaction_for_entry(self.state, entry)
        if progress is None:
            return
        now = monotonic()
        if (
            progress.phase == "completing"
            and now >= progress.completion_visible_until
            and entry.status != "running"
        ):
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
            content = ThemedMarkdown(entry.content, colors) if entry.content else Text("Responding...", style=colors.text_dim)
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
        mascot = (
            "   ▄████▄   \n"
            "  █ ●  ● █  \n"
            "  █   ▾  █  \n"
            "  ████████  \n"
            "   ▀█  █▀   \n"
            "   ▄█  █▄   \n\n"
        )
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
        return Panel(body, box=box.ROUNDED, border_style=colors.primary, title=title, title_align="left", padding=(1, 1), expand=True)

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
        text.append(_activity_summary_text(summary, active=active), style=f"bold {colors.primary if not failed else tone}")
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
        members = [self.transcript.entries[item_id] for item_id in entry.member_ids if item_id in self.transcript.entries]
        latest_thinking = next(
            (member for member in reversed(members) if member.kind == TranscriptKind.THINKING and member.content.strip()),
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
        desired = [
            entry_id
            for entry_id in transcript.visible_ids()
        ]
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


class ActivityPane(Static):
    def __init__(self, state: AppState, **kwargs: Any) -> None:
        super().__init__("", id="live-activity", **kwargs)
        self.state = state
        # 平滑追帧的显示值属于渲染层瞬态，不放 AppState，避免污染 reducer 的可重放性；
        # 主题切换不重挂载 widget，此字段跨主题存活。App 重启后从 0 重新追帧（与 CC 一致）。
        self._displayed_tokens: int = 0
        self._stalled: bool = False

    def on_mount(self) -> None:
        self.set_interval(0.08, self.sync)

    def sync(self) -> None:
        live = self.state.live
        now = monotonic()
        if (
            live.phase == "thinking"
            and live.narration.thought_duration_ms is not None
            and now >= live.narration.thinking_visible_until
        ):
            duration_ms = live.narration.thought_duration_ms
            live.narration.thinking_started_at = None
            live.narration.thinking_visible_until = 0.0
            live.narration.thought_visible_until = now + 2.0
            live.phase = "thought"
            live.label = f"Thought for {max(1, (duration_ms + 999) // 1000)}s"
        self.display = (
            live.visible
            and live.phase in {"waiting", "tool", "shell", "composing", "thinking", "thought"}
            and self.state.composer.mode in {ComposerMode.PROMPT, ComposerMode.SHELL}
        )
        if not self.display:
            self.update("")
            return
        if live.phase == "thought" and now >= live.narration.thought_visible_until:
            live.visible = False
            self.update("")
            return
        colors = palette_for(self.state)
        self.styles.background = colors.utility_surface

        target = round(live.stream_chars / 4)
        self._displayed_tokens = _next_displayed_tokens(self._displayed_tokens, target)
        self._stalled = _stalled_state(live.phase, live.last_stream_at, now)

        # CC 帧统一 120ms/帧；80ms tick 下 int() 取整自然跳帧。
        frame = CC_FRAMES[int(now / 0.12) % len(CC_FRAMES)]
        elapsed_ms = int((now - live.run_started_at) * 1000) if live.run_started_at else 0
        width = self.size.width or self.app.size.width
        thinking_word = "thinking" if live.phase == "thinking" else None
        self.update(
            _compose_activity_line(
                colors=colors,
                frame=frame,
                verb=live.label or "Running...",
                thinking_word=thinking_word,
                elapsed_ms=max(0, elapsed_ms),
                tokens=self._displayed_tokens,
                width=width,
                stalled=self._stalled,
            )
        )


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


class WorkspacePane(Static):
    def __init__(self, state: AppState, **kwargs: Any) -> None:
        super().__init__("", id="workspace-pane", **kwargs)
        self.state = state

    def sync(self) -> None:
        workspace = self.state.workspace
        tasks = [workspace.tasks[item_id] for item_id in workspace.task_order if item_id in workspace.tasks]
        self.display = workspace.pane_visible and bool(tasks)
        if not self.display:
            self.update("")
            return
        colors = palette_for(self.state)
        self.styles.background = colors.utility_surface
        width = max(1, self.size.width or self.app.size.width)
        text = Text("─" * width, style=colors.border)
        if tasks:
            text.append("\n  Todo", style=f"bold {colors.primary}")
            if workspace.tasks_expanded:
                for task in _visible_tasks(tasks):
                    status = str(task.get("status") or "pending")
                    label = str(task.get("activeForm") or task.get("active_form") or task.get("subject") or task.get("id") or "Task")
                    owner = str(task.get("owner") or "")
                    blocked = [str(item) for item in task.get("blockedBy", []) if item]
                    marker, style = _task_marker(status, self.state)
                    text.append(f"\n  {marker} {label}", style=style)
                    detail = " · ".join(item for item in (owner and f"owner {owner}", blocked and f"blocked by {','.join(blocked)}") if item)
                    if detail:
                        text.append(f" ({detail})", style=colors.text_dim)
                if len(tasks) > 5:
                    text.append(f"\n  … +{len(tasks) - 5} more · ctrl+t to expand", style=colors.text_dim)
        self.update(text)


class QueuePane(Static):
    def __init__(self, state: AppState, **kwargs: Any) -> None:
        super().__init__("", id="queue-pane", **kwargs)
        self.state = state

    def sync(self) -> None:
        items = self.state.queue.items
        self.display = bool(items)
        if not items:
            self.update("")
            return
        colors = palette_for(self.state)
        self.styles.background = colors.utility_surface
        text = Text("─" * max(1, self.size.width or self.app.size.width), style=colors.border)
        for item in items[:4]:
            if item.submission.shell:
                text.append(f"\n  ❯ $ {_one_line(item.submission.display_text, 140)}", style=colors.shell_mode)
            else:
                text.append(f"\n  ❯ {_one_line(item.submission.display_text, 140)}", style=colors.accent)
        has_steerable = any(not item.submission.shell for item in items)
        hint = "↑ to edit · ctrl+s to steer immediately" if self.state.footer.busy and has_steerable else "↑ to edit · will send after current task"
        text.append(f"\n  {hint}", style=colors.text_dim)
        self.update(text)


class CompletionMenu(Static):
    VISIBLE_ITEMS = 3

    class Selected(Message):
        def __init__(self, index: int) -> None:
            super().__init__()
            self.index = index

    def __init__(self, state: AppState, **kwargs: Any) -> None:
        super().__init__("", id="completion-menu", **kwargs)
        self.state = state
        self.visible_items = self.VISIBLE_ITEMS

    def sync(self, *, visible_items: int | None = None) -> None:
        if visible_items is not None:
            self.visible_items = max(0, min(self.VISIBLE_ITEMS, visible_items))
        items = self.state.composer.completion_items
        self.display = bool(items) and self.visible_items > 0
        if not self.display:
            self.update("")
            return
        colors = palette_for(self.state)
        text = Text()
        selected_index = min(self.state.composer.completion_index, len(items) - 1)
        start = _completion_window_start(selected_index, len(items), self.visible_items)
        # Textual may dispatch the first text-change before this menu has a layout size.
        available_width = max(1, (self.size.width or self.app.size.width) - 2)
        command_width = min(34, max(18, available_width - 12))
        for index in range(start, min(len(items), start + self.visible_items)):
            if text:
                text.append("\n")
            item = items[index]
            selected = index == self.state.composer.completion_index
            line = Text("❯ " if selected else "  ", style=colors.accent)
            label = _one_line(str(item.get("label") or ""), command_width).ljust(command_width)
            line.append(label, style=f"bold {colors.primary}" if selected else colors.text)
            detail = str(item.get("detail") or "")
            if detail:
                line.append(f"  {detail}", style=colors.text_dim)
            line.truncate(available_width, overflow="ellipsis")
            text.append_text(line)
        self.update(text)

    def on_mouse_up(self, event: events.MouseUp) -> None:
        items = self.state.composer.completion_items
        if not items or not self.display:
            return
        selected = min(self.state.composer.completion_index, len(items) - 1)
        start = _completion_window_start(selected, len(items), self.visible_items)
        row = event.y - self.region.y
        index = start + row
        if 0 <= index < min(len(items), start + self.visible_items):
            event.stop()
            self.post_message(self.Selected(index))


class AgentPanel(Static):
    """Compact in-process navigator for active background subagents."""

    def __init__(self, state: AppState, **kwargs: Any) -> None:
        super().__init__("", id="agent-panel", **kwargs)
        self.state = state

    def sync(self) -> None:
        agent_ids = self.state.panel_background_agent_ids()
        team = self.state.workspace.team
        self.display = bool(agent_ids) or bool(team and team.get("enabled"))
        if not self.display:
            self.update("")
            return
        colors = palette_for(self.state)
        self.styles.background = colors.utility_surface
        navigation = self.state.navigation
        selected = navigation.selected_subagent_id
        text = Text()
        hint = "Enter view · x stop · ↑/↓ navigate" if navigation.agent_panel_active else "↓ to manage"
        text.append(hint, style=colors.text_dim)
        if team and team.get("enabled"):
            team_id = str(team.get("team_id") or "team")
            status = str(team.get("team_status") or "active")
            text.append(f"\nTeam {team_id} [{status}]", style=f"bold {colors.primary}")
            member_ids = [str(item) for item in team.get("member_ids") or []]
            member_names = dict(team.get("member_names") or {})
            for member_id in member_ids:
                member = self.state.workspace.agents.get(member_id)
                phase = member.phase if member is not None else ("leader" if member_id == team.get("leader_agent_id") else "idle")
                name = member.name if member is not None else (str(member_names.get(member_id) or member_id))
                text.append(f"\n  ○ {name} [{phase}]", style=colors.text_dim)
        rows: list[tuple[str, str, str]] = [("", "main", "")]
        rows.extend(
            (
                agent_id,
                f"{self.state.collapsed_idle_agent_count()} idle agents" if agent_id == IDLE_AGENTS_ROW else self.state.workspace.agents[agent_id].name,
                "Enter to expand" if agent_id == IDLE_AGENTS_ROW else self.state.workspace.agents[agent_id].task,
            )
            for agent_id in agent_ids
        )
        for agent_id, name, task in rows:
            active = navigation.agent_panel_active and agent_id == selected
            marker = "›" if active else "○"
            style = f"bold {colors.primary}" if active else colors.text_dim
            phase = ""
            if agent_id and agent_id != IDLE_AGENTS_ROW:
                phase = f" [{self.state.workspace.agents[agent_id].phase}]"
            text.append(f"\n{marker} {name}{phase}", style=style)
            if not agent_id:
                continue
            if agent_id == IDLE_AGENTS_ROW:
                text.append(f"  {task}", style=colors.text_muted)
                continue
            agent = self.state.workspace.agents[agent_id]
            detail = agent.error or agent.latest_activity or task
            if agent.output_scan == "warning":
                detail = "Output scan warning: " + detail
            text.append(f"  {_one_line(detail, 100)}", style=colors.text_dim)
            stats = _agent_stats(agent).removeprefix(" · ")
            if stats:
                text.append(f"  {stats}", style=colors.text_muted)
            if agent.worktree_path and agent.phase in {"completed", "blocked", "failed", "paused"}:
                text.append(f"  worktree: {_one_line(agent.worktree_path, 100)}", style=colors.text_muted)
        self.update(text)


class PromptEditor(TextArea):
    class LayoutChanged(Message):
        pass

    class Submitted(Message):
        def __init__(self, text: str) -> None:
            super().__init__()
            self.text = text

    class CompletionAccepted(Message):
        pass

    class HistorySearchRequested(Message):
        pass

    class HelpRequested(Message):
        pass

    class StashRequested(Message):
        pass

    class ExternalEditorRequested(Message):
        pass

    class ShellCancelled(Message):
        pass

    class HistoryNavigationRequested(Message):
        def __init__(self, direction: str) -> None:
            super().__init__()
            self.direction = direction

    class RecallLatestRequested(Message):
        pass

    class AgentNavigationRequested(Message):
        def __init__(self, direction: str) -> None:
            super().__init__()
            self.direction = direction

    class StopSelectedAgentRequested(Message):
        pass

    class OpenSelectedAgentRequested(Message):
        pass

    def __init__(self, **kwargs: Any) -> None:
        super().__init__("", id="prompt-editor", soft_wrap=True, show_line_numbers=False, compact=True, placeholder="Ask AgentLab, type / for commands", **kwargs)

    def load_text(self, text: str) -> None:
        """Programmatic recalls behave like a user-pasted draft: cursor at end."""

        super().load_text(text)
        self.cursor_location = (text.count("\n"), len(text.rsplit("\n", 1)[-1]))

    def _is_binding(self, action: str, key: str) -> bool:
        config = getattr(self.app, "tui_config", None)
        bindings = config.effective_keybindings() if config is not None else DEFAULT_KEYBINDINGS
        return key in bindings.get(action, ())

    def _vim_state(self):
        return getattr(getattr(self.app, "state", None), "composer", None)

    def _set_vim_mode(self, mode: VimMode) -> None:
        state = self._vim_state()
        if state is None:
            return
        state.vim_mode = mode
        self.set_class(mode == VimMode.NORMAL, "vim-normal")

    def _handle_vim_normal_key(self, event: events.Key) -> bool:
        state = self._vim_state()
        if state is None or not state.vim_enabled or state.vim_mode == VimMode.INSERT:
            return False
        key = event.key
        if state.vim_mode == VimMode.VISUAL:
            if key == "escape":
                self.selection = type(self.selection).cursor(self.cursor_location)
                self._set_vim_mode(VimMode.NORMAL)
            elif key in {"h", "left"}:
                self.action_cursor_left(select=True)
            elif key in {"l", "right"}:
                self.action_cursor_right(select=True)
            elif key in {"j", "down"}:
                self.action_cursor_down(select=True)
            elif key in {"k", "up"}:
                self.action_cursor_up(select=True)
            elif key in {"d", "x"}:
                self.action_delete_right()
                self._set_vim_mode(VimMode.NORMAL)
            elif key == "y":
                state.kill_ring = self.selected_text
                self._set_vim_mode(VimMode.NORMAL)
            else:
                return False
            event.stop(); event.prevent_default()
            return True
        actions: dict[str, tuple[str, bool]] = {
            "h": ("action_cursor_left", False), "left": ("action_cursor_left", False),
            "l": ("action_cursor_right", False), "right": ("action_cursor_right", False),
            "j": ("action_cursor_down", False), "down": ("action_cursor_down", False),
            "k": ("action_cursor_up", False), "up": ("action_cursor_up", False),
            "w": ("action_cursor_word_right", False), "b": ("action_cursor_word_left", False),
            "0": ("action_cursor_line_start", False), "$": ("action_cursor_line_end", False),
        }
        if key in actions:
            getattr(self, actions[key][0])()
        elif key == "i":
            self._set_vim_mode(VimMode.INSERT)
        elif key == "a":
            self.action_cursor_right(); self._set_vim_mode(VimMode.INSERT)
        elif key == "I":
            self.action_cursor_line_start(); self._set_vim_mode(VimMode.INSERT)
        elif key == "A":
            self.action_cursor_line_end(); self._set_vim_mode(VimMode.INSERT)
        elif key == "o":
            self.action_cursor_line_end(); self.insert("\n"); self._set_vim_mode(VimMode.INSERT)
        elif key == "O":
            self.action_cursor_line_start(); self.insert("\n"); self.action_cursor_up(); self._set_vim_mode(VimMode.INSERT)
        elif key == "v":
            self._set_vim_mode(VimMode.VISUAL)
        elif key == "x":
            self.action_delete_right()
        elif key == "d":
            self.action_delete_line()
        elif key == "u":
            self.action_undo()
        elif key == "ctrl+r":
            self.action_redo()
        elif key in {"p", "P"} and state.kill_ring:
            self.insert(state.kill_ring)
        else:
            return False
        event.stop(); event.prevent_default()
        return True

    async def on_key(self, event: events.Key) -> None:
        state = self._vim_state()
        if state is not None and state.vim_enabled and state.vim_mode == VimMode.INSERT and event.key == "escape":
            event.stop()
            event.prevent_default()
            self._set_vim_mode(VimMode.NORMAL)
            return
        if self._handle_vim_normal_key(event):
            return
        if self._is_binding("submit", event.key):
            event.stop()
            event.prevent_default()
            row, column = self.cursor_location
            if column and self.document.get_line(row)[:column].endswith("\\"):
                self.action_delete_left()
                self.insert("\n")
                return
            self.post_message(self.Submitted(self.text))
            return
        if self._is_binding("newline", event.key):
            event.stop()
            event.prevent_default()
            self.insert("\n")
            return
        if self._is_binding("accept_completion", event.key):
            event.stop()
            event.prevent_default()
            self.post_message(self.CompletionAccepted())
            return
        if self._is_binding("history_search", event.key):
            event.stop()
            event.prevent_default()
            self.post_message(self.HistorySearchRequested())
            return
        if self._is_binding("stash", event.key):
            event.stop()
            event.prevent_default()
            self.post_message(self.StashRequested())
            return
        if self._is_binding("external_editor", event.key):
            event.stop()
            event.prevent_default()
            self.post_message(self.ExternalEditorRequested())
            return
        if self._is_binding("help", event.key) and not self.text:
            event.stop()
            event.prevent_default()
            self.post_message(self.HelpRequested())
            return
        if event.key == "ctrl+u":
            event.stop()
            event.prevent_default()
            self.action_delete_to_start_of_line()
            return
        if event.key == "ctrl+k":
            event.stop()
            event.prevent_default()
            self.action_delete_to_end_of_line()
            return
        if event.key == "ctrl+w":
            event.stop()
            event.prevent_default()
            self.action_delete_word_left()
            return
        if self._is_binding("undo", event.key):
            event.stop()
            event.prevent_default()
            self.action_undo()
            return
        if event.key in {"shift+up", "shift+down"} and not self.text:
            event.stop()
            event.prevent_default()
            self.post_message(self.AgentNavigationRequested("up" if event.key == "shift+up" else "down"))
            return
        if event.key == "backspace" and not self.text and self.has_class("shell-mode"):
            event.stop()
            event.prevent_default()
            self.post_message(self.ShellCancelled())
            return
        if event.key == "ctrl+up" and not self.text:
            event.stop()
            event.prevent_default()
            self.post_message(self.RecallLatestRequested())
            return
        completion_active = bool(getattr(getattr(self.app, "state", None), "composer", None) and self.app.state.composer.completion_items)
        if not completion_active and event.key in self._history_keys() and (not self.text or self.has_class("history-navigation") or self._at_history_boundary(event.key)):
            event.stop()
            event.prevent_default()
            self.post_message(self.HistoryNavigationRequested("up" if event.key in self._previous_history_keys() else "down"))
            return
        if event.key == "k" and not self.text and self.has_class("agent-panel-active"):
            event.stop()
            event.prevent_default()
            self.post_message(self.StopSelectedAgentRequested())
            return
        if event.key == "f" and not self.text and self.has_class("agent-panel-active"):
            event.stop()
            event.prevent_default()
            self.post_message(self.OpenSelectedAgentRequested())

    def _previous_history_keys(self) -> tuple[str, ...]:
        return tuple(self._binding_keys("history_previous"))

    def _history_keys(self) -> tuple[str, ...]:
        return (*self._previous_history_keys(), *self._binding_keys("history_next"))

    def _binding_keys(self, action: str) -> tuple[str, ...]:
        config = getattr(self.app, "tui_config", None)
        bindings = config.effective_keybindings() if config is not None else DEFAULT_KEYBINDINGS
        return tuple(bindings.get(action, ()))

    def _at_history_boundary(self, key: str) -> bool:
        return self.cursor_at_first_line if key in self._previous_history_keys() else self.cursor_at_last_line

    def on_text_area_changed(self, _: TextArea.Changed) -> None:
        lines = max(1, self.text.count("\n") + 1)
        self.styles.height = min(8, lines)
        if isinstance(self.parent, PromptFrame):
            height = min(10, max(3, lines + 2))
            if self.parent.styles.height != height:
                self.parent.styles.height = height
                self.post_message(self.LayoutChanged())


class PromptFrame(Horizontal):
    def compose(self) -> ComposeResult:
        yield Static(">", id="prompt-marker")
        yield PromptEditor()

    def sync(self, state: AppState) -> None:
        shell = state.composer.mode == ComposerMode.SHELL
        self.set_class(shell, "shell-mode")
        self.styles.background = palette_for(state).surface
        marker = self.query_one("#prompt-marker", Static)
        marker.update("!" if shell else ">")
        self.border_title = " ! shell mode " if shell else ""
        editor = self.query_one(PromptEditor)
        editor.set_class(state.composer.vim_enabled, "vim-enabled")
        editor.set_class(state.composer.vim_mode == VimMode.NORMAL, "vim-normal")


class DecisionEditor(TextArea):
    class Submitted(Message):
        pass

    async def on_key(self, event: events.Key) -> None:
        if event.key == "enter":
            event.stop()
            event.prevent_default()
            self.post_message(self.Submitted())


class DecisionPanel(Vertical):
    can_focus = True

    class Resolved(Message):
        def __init__(self, request_id: str, action: str, text: str = "") -> None:
            super().__init__()
            self.request_id = request_id
            self.action = action
            self.text = text

    def __init__(self, state: AppState, **kwargs: Any) -> None:
        super().__init__(id="decision-panel", **kwargs)
        self.state = state
        self.request: DecisionRequest | None = None
        self._actions: list[tuple[str, str]] = []
        # Multi-question AskUserQuestion state: which question is shown and the
        # per-question selections gathered so far.
        self._questions: list[dict[str, Any]] = []
        self._q_index: int = 0
        self._selections: dict[int, list[str]] = {}
        self._custom_answers: dict[int, str] = {}

    def compose(self) -> ComposeResult:
        yield Static("", id="decision-title")
        yield Static("", id="decision-body")
        yield Static("", id="decision-options")
        yield DecisionEditor("", id="decision-editor", compact=True, soft_wrap=True, show_line_numbers=False)
        yield Static("", id="decision-hint")

    def sync(self, request: DecisionRequest | None) -> None:
        previous_id = self.request.id if self.request is not None else ""
        self.request = request
        self.display = request is not None
        if request is None or not self.is_mounted:
            return
        if previous_id != request.id:
            self.state.composer.decision_index = 0
            self.state.composer.decision_feedback = False
            self.query_one("#decision-editor", TextArea).load_text("")
            self._questions = _question_payloads(request.payload) if request.kind == DecisionKind.QUESTION else []
            self._q_index = 0
            self._selections = {}
            self._custom_answers = {}
        if request.kind == DecisionKind.QUESTION:
            title, body, self._actions = self._question_view(request)
        else:
            title, body, self._actions = _decision_content(request)
        # Short terminals retain the established four-action approval layout;
        # persistent scope choices remain available once there is room to show
        # their intent without pushing the composer off-screen.
        if request.kind == DecisionKind.APPROVAL and self.app.size.height < 22:
            self._actions = [
                ("Allow once", "approve"),
                ("Allow for session", "approve_session"),
                ("Deny", "deny"),
                ("Give guidance", "guidance"),
            ]
        colors = palette_for(self.state)
        self.query_one("#decision-title", Static).update(Text(f"▶ {title}", style=f"bold {colors.warning}"))
        self.query_one("#decision-body", Static).update(Text(body, style=colors.text) if isinstance(body, str) else body)
        self._sync_options()
        if previous_id != request.id:
            self.call_after_refresh(self.focus)

    def _sync_options(self) -> None:
        colors = palette_for(self.state)
        selected = min(self.state.composer.decision_index, max(0, len(self._actions) - 1))
        self.state.composer.decision_index = selected
        text = Text()
        for index, (label, _) in enumerate(self._actions):
            if index:
                text.append("\n")
            active = index == selected
            text.append("  ▶ " if active else "    ", style=colors.accent)
            text.append(f"{index + 1}. {label}", style=f"bold {colors.accent}" if active else colors.text_strong)
        self.query_one("#decision-options", Static).update(text)
        editor = self.query_one("#decision-editor", TextArea)
        action = self._actions[selected][1] if self._actions else ""
        editor.display = self.state.composer.decision_feedback or self._always_needs_text(action)
        editor.placeholder = "Type feedback or an answer"
        hint = "↑/↓ select · number choose · enter confirm"
        if editor.display:
            hint += " · type text before confirming"
        self.query_one("#decision-hint", Static).update(Text(hint, style=colors.text_dim))

    async def on_key(self, event: events.Key) -> None:
        if self.request is None or not self._actions:
            return
        if self.query_one("#decision-editor", TextArea).has_focus:
            return
        if event.key in {"up", "down"}:
            event.stop()
            delta = -1 if event.key == "up" else 1
            self.state.composer.decision_index = (self.state.composer.decision_index + delta) % len(self._actions)
            self.state.composer.decision_feedback = False
            self._sync_options()
            return
        if len(event.character or "") == 1 and (event.character or "").isdigit():
            index = int(event.character or "0") - 1
            if 0 <= index < len(self._actions):
                event.stop()
                event.prevent_default()
                self.state.composer.decision_index = index
                await self._choose()
            return
        if event.key == "enter":
            event.stop()
            event.prevent_default()
            await self._choose()

    async def on_decision_editor_submitted(self, message: DecisionEditor.Submitted) -> None:
        message.stop()
        await self._choose()

    async def on_click(self, event: events.Click) -> None:
        if self.request is None or not self._actions:
            return
        options = self.query_one("#decision-options", Static)
        index = event.screen_y - options.region.y
        if 0 <= index < len(self._actions):
            self.state.composer.decision_index = index
            await self._choose()

    async def _choose(self) -> None:
        if self.request is None or not self._actions:
            return
        label, action = self._actions[self.state.composer.decision_index]
        editor = self.query_one("#decision-editor", TextArea)
        if self._needs_feedback(action) and not editor.has_focus:
            self.state.composer.decision_feedback = True
            self._sync_options()
            self.call_after_refresh(editor.focus)
            return
        if self.request.kind == DecisionKind.QUESTION:
            self._question_choose(label, action, editor.text.strip())
            return
        value = editor.text.strip()
        self.post_message(self.Resolved(self.request.id, "submit" if action == "submit_custom" else action, value))

    def _question_choose(self, label: str, action: str, value: str) -> None:
        """Handle an AskUserQuestion interaction inside the panel.

        Single-select options advance to the next question (or finish the last);
        multi-select options toggle in-place and need an explicit confirm. Only
        the final submission posts a Resolved message, carrying a JSON payload
        of per-question answers.
        """
        assert self.request is not None
        if action == "cancel":
            self.post_message(self.Resolved(self.request.id, "cancel", ""))
            return
        if action == "back":
            self._q_index = max(0, self._q_index - 1)
            self._reload_question()
            return
        if action in {"pick", "toggle"}:
            self._custom_answers.pop(self._q_index, None)
            clean = label[2:] if label.startswith("✓ ") else label
            question = self._questions[self._q_index] if self._questions else {}
            if question.get("multiSelect"):
                current = set(self._selections.get(self._q_index, []))
                if clean in current:
                    current.discard(clean)
                else:
                    current.add(clean)
                self._selections[self._q_index] = sorted(current)
                self._reload_question()
            else:
                self._selections[self._q_index] = [clean]
                self._advance_question()
            return
        if action in {"confirm", "next"}:
            self._advance_question()
            return
        if action == "finish":
            self._finish_question()
            return
        if action == "submit_custom":
            if value:
                self._custom_answers[self._q_index] = value
                self._selections.pop(self._q_index, None)
                self._advance_question()
            return

    def _question_view(self, request: DecisionRequest) -> tuple[str, str, list[tuple[str, str]]]:
        questions = self._questions
        if not questions:
            return ("Question", "No questions.", [("Cancel", "cancel")])
        index = min(self._q_index, len(questions) - 1)
        question = questions[index]
        options = [str(item.get("label") if isinstance(item, dict) else item) for item in question.get("options", [])]
        multi = bool(question.get("multiSelect"))
        selected = set(self._selections.get(index, []))
        actions: list[tuple[str, str]] = []
        for option in options:
            if multi:
                actions.append((("✓ " if option in selected else "") + option, "toggle"))
            else:
                actions.append((option, "pick"))
        if multi:
            actions.append(("Confirm selection", "confirm"))
        actions.append(("Type another answer", "submit_custom"))
        if index > 0:
            actions.append(("← Previous question", "back"))
        actions.append(("Cancel", "cancel"))
        header = str(question.get("header") or "")
        body = f"[{header}] {question.get('question', '')}" if header else str(question.get("question", ""))
        return (f"Question {index + 1}/{len(questions)}", body, actions)

    def _reload_question(self) -> None:
        if self.request is None or not self.is_mounted:
            return
        title, body, self._actions = self._question_view(self.request)
        colors = palette_for(self.state)
        self.query_one("#decision-title", Static).update(Text(f"▶ {title}", style=f"bold {colors.warning}"))
        self.query_one("#decision-body", Static).update(Text(body, style=colors.text))
        self.state.composer.decision_index = 0
        self.state.composer.decision_feedback = False
        self.query_one("#decision-editor", TextArea).load_text(self._custom_answers.get(self._q_index, ""))
        self._sync_options()
        self.call_after_refresh(self.focus)

    def _advance_question(self) -> None:
        if self._q_index + 1 >= len(self._questions):
            self._finish_question()
            return
        self._q_index += 1
        self._reload_question()

    def _finish_question(self) -> None:
        if self.request is None:
            return
        answers: list[dict[str, Any]] = []
        for index, question in enumerate(self._questions):
            if index in self._custom_answers:
                selected: list[str] = []
                answer = self._custom_answers[index]
            else:
                selected = self._selections.get(index, [])
                answer = ", ".join(selected)
            answers.append({"question": str(question.get("question", "")), "selected": selected, "answer": answer})
        self.post_message(self.Resolved(self.request.id, "submit", json.dumps({"questions": answers}, ensure_ascii=False)))

    def _needs_feedback(self, action: str) -> bool:
        return action in {"guidance", "continue_planning", "submit_custom"} or self._always_needs_text(action)

    def _always_needs_text(self, action: str) -> bool:
        return bool(self.request is not None and self.request.kind == DecisionKind.QUESTION and action == "submit_custom")


class ComposerSlot(Vertical):
    def __init__(self, state: AppState, **kwargs: Any) -> None:
        super().__init__(id="composer-slot", **kwargs)
        self.state = state

    def compose(self) -> ComposeResult:
        yield PromptFrame(id="prompt-frame")
        yield DecisionPanel(self.state)

    def sync(self, request: DecisionRequest | None = None) -> None:
        frame = self.query_one(PromptFrame)
        editor = self.query_one(PromptEditor)
        decision = self.query_one(DecisionPanel)
        overlay_active = bool(getattr(self.app, "secondary_overlay_active", False))
        self.display = not overlay_active
        prompt_visible = not overlay_active and self.state.composer.mode in {ComposerMode.PROMPT, ComposerMode.SHELL}
        frame.display = prompt_visible
        editor.display = prompt_visible
        editor.set_class(self.state.composer.mode == ComposerMode.SHELL, "shell-mode")
        editor.set_class(self.state.navigation.agent_panel_active, "agent-panel-active")
        editor.placeholder = self.state.composer.placeholder
        frame.sync(self.state)
        decision.state = self.state
        decision.sync(None if overlay_active else request)
        if overlay_active:
            decision.display = False
            self.styles.height = 0
            self.styles.max_height = 0
            return
        if decision.display:
            # A fixed composer height from the preceding prompt must not cap
            # the decision panel's intrinsic measurement.
            # Reserve the panel's final row as well as its content so a
            # short approval prompt does not grow a distracting scrollbar.
            desired_height = 2 + decision.get_content_height(self.app.size, self.app.size, self.app.size.width)
        else:
            desired_height = self.get_content_height(self.app.size, self.app.size, self.app.size.width)
        desired_height = max(3, min(18, desired_height))
        self.styles.height = desired_height
        # The parent lower-chrome has an explicit height budget. Recompute it
        # now instead of waiting for a later Textual layout message.
        if self.is_mounted:
            self.app._sync_flow_layout()


class TwoLineFooter(Vertical):
    def __init__(self, state: AppState, **kwargs: Any) -> None:
        super().__init__(id="two-line-footer", **kwargs)
        self.state = state

    def compose(self) -> ComposeResult:
        yield Static("", id="footer-primary")
        yield Static("", id="footer-secondary")

    def on_mount(self) -> None:
        self.set_interval(1.0, self.sync)

    def sync(self) -> None:
        footer = self.state.footer
        colors = palette_for(self.state)
        self.styles.background = colors.utility_surface
        width = max(1, self.size.width or self.app.size.width)
        first = Text()
        mode_label, mode_style = _mode_indicator(footer.mode, colors)
        if mode_label:
            first.append(mode_label, style=mode_style)
        model = footer.model + (f" thinking: {footer.thinking}" if footer.thinking else "")
        _append_segment(first, model, f"bold {colors.text}")
        if footer.active_tasks:
            _append_segment(first, f"[{footer.active_tasks} tasks running]", colors.primary)
        if footer.active_agents:
            _append_segment(first, f"[{footer.active_agents} agents running]", colors.primary)
        _append_segment(first, _shorten_cwd(footer.cwd), colors.text_dim)
        if footer.git_branch not in {"", "no-git"}:
            _append_segment(first, footer.git_branch, colors.text_dim)
        tip_index = int(monotonic() // 10) % len(FOOTER_TIPS)
        primary_tip = "(shift+tab to cycle)" if mode_label else FOOTER_TIPS[tip_index]
        pair = primary_tip + " | " + FOOTER_TIPS[(tip_index + 1) % len(FOOTER_TIPS)]
        tip = pair if first.cell_len + len(pair) + 2 <= width else primary_tip
        if first.cell_len + len(tip) + 2 <= width:
            first.append(" " * (width - first.cell_len - len(tip)))
            first.append(tip, style=colors.text_muted)
        first.truncate(width, overflow="ellipsis")

        context = ""
        if footer.context_window:
            percentage = min(100, round(footer.context_tokens / footer.context_window * 100))
            context = (
                f"context: {percentage}% ({_format_tokens(footer.context_tokens)}/{_format_tokens(footer.context_window)})"
                f" left {_format_tokens(footer.context_remaining)}"
            )
            if footer.context_auto_threshold:
                context += f" auto@{_format_tokens(footer.context_auto_threshold)}"
            if footer.context_last_compact != "none":
                context += f" last:{footer.context_last_compact}"
        budget = ""
        if footer.main_model_calls or footer.auxiliary_model_calls:
            budget = f"calls: {footer.main_model_calls}+{footer.auxiliary_model_calls}"
            if footer.budget_continuations:
                budget += f" | continued: {footer.budget_continuations}"
        notice = footer.notice
        if notice:
            second = Text(_one_line(notice, width), style=f"bold {colors.warning}")
        elif context:
            second = Text(context, style=colors.text)
        else:
            second = Text(budget, style=colors.text_dim)
        second.truncate(width, overflow="ellipsis")
        self.query_one("#footer-primary", Static).update(first)
        self.query_one("#footer-secondary", Static).update(second)


def _question_payloads(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract the questions array from an AskUserQuestion decision payload.

    The tool now sends a Claude Code style `questions` array. A legacy flat
    {question, options: [...]} payload is wrapped into a single question so
    direct callers and old transcripts keep rendering.
    """
    questions = payload.get("questions")
    if isinstance(questions, list) and questions:
        return questions
    question = payload.get("question")
    options = payload.get("options")
    if question and isinstance(options, list) and len(options) >= 2:
        return [{"question": str(question), "header": "", "options": [{"label": str(item)} for item in options], "multiSelect": False}]
    return []


def _decision_content(request: DecisionRequest) -> tuple[str, str, list[tuple[str, str]]]:
    payload = request.payload
    if request.kind == DecisionKind.APPROVAL:
        tool = str(payload.get("tool_name") or "tool").replace("_", " ")
        if payload.get("shell_domain_approval"):
            host = str(payload.get("shell_host") or "this hostname")
            return (
                f"Allow Bash to connect to {host}?",
                "The foreground command is paused at the local domain proxy. Approval lasts for this session.",
                [("Allow for session", "approve_session"), ("Deny", "deny")],
            )
        if payload.get("web_domain_approval"):
            host = str(payload.get("web_host") or "this hostname")
            return (
                f"Allow {host}?",
                f"AgentLab will fetch this public hostname. Permanent approval stores exactly {host} in your user configuration.",
                [("Always allow this host", "approve_user_web_host"), ("Allow for session", "approve_session"), ("Deny", "deny"), ("Give guidance", "guidance")],
            )
        return (
            f"Approve {tool}?",
            _approval_body(payload),
            [
                ("Allow once", "approve"),
                ("Allow for session", "approve_session"),
                ("Always allow for AgentLab user", "approve_user"),
                ("Always allow for this project", "approve_project"),
                ("Always allow locally", "approve_local"),
                ("Deny", "deny"),
                ("Give guidance", "guidance"),
            ],
        )
    if request.kind == DecisionKind.QUESTION:
        # The interactive DecisionPanel renders AskUserQuestion via
        # _question_view(); this flat branch only backs the legacy single
        # question payload for callers that bypass the panel.
        question = _question_payloads(payload)
        if not question:
            return ("Question", "", [("Cancel", "cancel")])
        options = [str(item.get("label") if isinstance(item, dict) else item) for item in question[0].get("options", [])]
        actions = [(option, "submit") for option in options]
        actions.append(("Type another answer", "submit_custom"))
        actions.append(("Cancel", "cancel"))
        return ("Question", str(question[0].get("question") or ""), actions)
    if request.kind == DecisionKind.PLAN_REVIEW:
        return (
            "Ready to build with this plan?",
            str(payload.get("markdown") or payload.get("title") or "Review the proposed plan."),
            [("Run with default permissions", "approve_default"), ("Accept edits", "approve_accept_edits"), ("Run automatically", "approve_auto"), ("Keep planning", "continue_planning")],
        )
    if request.kind == DecisionKind.PROJECT_TRUST:
        digest = str(payload.get("settings_digest") or "")[:16]
        ignored = payload.get("ignored_fields") or []
        restricted = f" Restricted fields: {', '.join(str(item) for item in ignored[:6])}." if ignored else ""
        return (
            "Trust workspace settings?",
            f"Trust is bound to this workspace, its Git identity, and settings digest {digest}. Any settings change requires a new decision.{restricted}",
            [("Trust this version", "trust"), ("Keep restricted", "deny")],
        )
    files = payload.get("changed_files") or []
    return ("Apply sandbox diff?", f"Apply {len(files)} changed files?", [("Apply", "approve"), ("Discard", "deny"), ("Preview diff", "diff")])


def _compact_mapping(value: Any) -> str:
    if not isinstance(value, dict):
        return str(value)
    return "\n".join(f"{key}: {str(item)[:240]}" for key, item in list(value.items())[:8])


def _approval_body(payload: dict[str, Any]) -> str:
    lines = [_compact_mapping(payload.get("arguments") or {})]
    for label, key in (
        ("Reason", "permission_reason"),
        ("Rule", "matched_rule"),
        ("Mode", "matched_mode"),
        ("Risk", "permission_risk"),
        ("Sandbox", "shell_sandbox_backend"),
        ("Subcommands", "shell_subcommands"),
        ("Redirects", "shell_redirects"),
        ("Hosts", "shell_hosts"),
        ("Workspace write", "shell_workspace_write"),
        ("Rewindable", "rewindable"),
        ("Snapshot", "snapshot_error"),
        ("Allow write", "shell_filesystem_allow_write"),
        ("Deny write", "shell_filesystem_deny_write"),
        ("Deny read", "shell_filesystem_deny_read"),
    ):
        value = payload.get(key)
        if value:
            lines.append(f"{label}: {value}")
    subagent = payload.get("subagent") or {}
    if isinstance(subagent, dict) and subagent:
        lines.append(f"Agent: {subagent.get('agent_name') or subagent.get('agent') or subagent.get('agent_id') or 'subagent'}")
    return "\n".join(line for line in lines if line)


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
    return {"error": colors.error, "warning": colors.warning, "success": colors.success, "running": colors.text}.get(tone, colors.text_dim)


def _task_marker(status: str, state: AppState) -> tuple[str, str]:
    colors = palette_for(state)
    if status in {"completed", "done"}:
        return "✓", f"strike {colors.text_dim}"
    if status in {"in_progress", "running"}:
        return "●", f"bold {colors.text}"
    if status in {"failed", "blocked", "cancelled"}:
        return "✗", colors.error
    return "○", colors.text


def _visible_tasks(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    active = [item for item in tasks if str(item.get("status") or "") in {"in_progress", "running"}]
    pending = [item for item in tasks if str(item.get("status") or "pending") == "pending"]
    done = [item for item in tasks if item not in active and item not in pending]
    selected = [*active[:5]]
    selected.extend(pending[: max(0, 4 - len(selected))])
    if len(selected) < 5 and done:
        selected.append(done[-1])
    return selected[:5]


def _agent_elapsed_ms(agent: AgentViewState | None) -> int:
    if agent is None:
        return 0
    if agent.duration_ms:
        return agent.duration_ms
    if agent.started_at:
        end = agent.finished_at or monotonic()
        return max(0, round((end - agent.started_at) * 1000))
    return 0


def _agent_stats(agent: AgentViewState | None) -> str:
    if agent is None:
        return ""
    parts = [f"{agent.tool_count} {'tool' if agent.tool_count == 1 else 'tools'}"]
    elapsed = _agent_elapsed_ms(agent)
    if elapsed:
        parts.append(_format_duration(elapsed))
    if agent.tokens:
        parts.append(f"{_format_tokens(agent.tokens)} tokens")
    return " · " + " · ".join(parts)


def _phase_label(phase: str) -> str:
    return {"completed": "✓ Completed", "failed": "✗ Failed", "cancelled": "⊘ Cancelled", "blocked": "Blocked", "paused": "Paused", "queued": "Waiting", "launching": "Launching"}.get(phase, "Running")


def _agent_phase_label(agent: AgentViewState) -> str:
    if agent.phase == "completed" and agent.outcome == "partial":
        return "✓ Completed (partial)"
    if agent.phase == "paused":
        return "Paused (resumable)"
    if agent.phase == "blocked":
        return "Blocked (action required)"
    return _phase_label(agent.phase)


def _mode_indicator(mode: str, colors) -> tuple[str, str]:
    """Keep the visible permission-mode treatment aligned with Claude Code."""

    indicators = {
        "acceptEdits": ("⏵⏵ accept edits on", f"bold {colors.mode_accept_edits}"),
        "plan": ("⏸ plan mode on", f"bold {colors.mode_plan}"),
        "auto": ("⏵⏵ auto mode on", f"bold {colors.warning}"),
    }
    return indicators.get(mode, ("", ""))


def _shorten_cwd(path: str) -> str:
    if not path:
        return ""
    parts = path.rstrip("/").split("/")
    if len(parts) <= 3:
        return path
    return "…/" + "/".join(parts[-3:])


def _append_segment(text: Text, value: str, style: str) -> None:
    if not value:
        return
    if text:
        text.append("  ")
    text.append(value, style=style)


def _format_tokens(value: int) -> str:
    if value < 1024:
        return str(value)
    return f"{value / 1024:.1f}k"


def _format_duration(milliseconds: int) -> str:
    seconds = milliseconds // 1000
    if seconds < 60:
        return f"{seconds}s"
    return f"{seconds // 60}m{seconds % 60}s"


def _next_displayed_tokens(displayed: int, target: int) -> int:
    """Claude Code 式平滑追帧：缺口大时大步逼近、小时步进，永不超调。

    ``displayed`` 是渲染层当前显示的估算值，``target`` 是流式字符数 / 4 的真实目标。
    80ms 轮询下每次推进有限步长，数字便以「极速增长但可读」的方式追上真实值。
    """
    gap = target - displayed
    if gap <= 0:
        return target
    if gap < 70:
        step = 3
    elif gap < 200:
        step = max(8, int(gap * 0.15))
    else:
        step = 50
    return min(target, displayed + step)


def _stalled_state(phase: str, last_stream_at: float, now: float) -> bool:
    """卡住检测：流式进行中（thinking/composing/waiting）3 秒无新字符则视为卡住。

    ``last_stream_at > 0`` 守卫避免 run 刚启动、首个 delta 到达前误报；
    tool 执行期（可能长时间无字符）不属于流式阶段，不触发。
    """
    return phase in {"thinking", "composing", "waiting"} and last_stream_at > 0 and now - last_stream_at > 3.0


def _compose_activity_line(
    *,
    colors: SemanticPalette,
    frame: str,
    verb: str,
    thinking_word: str | None,
    elapsed_ms: int,
    tokens: int,
    width: int,
    stalled: bool = False,
) -> Text:
    """组装 Claude Code 风格活动行：``[帧] Verb (thinking · 12s · ↓ 1.2k tokens)``。

    帧与动词用主色（卡住时换 error 色），括号内全部暗色小字。
    括号后缀按 优先级 thinking → timer → tokens 依次丢弃，宽度不足时从最不重要的开始砍，
    与 Claude Code 的渐进宽度门控一致。
    """
    accent = colors.error if stalled else colors.primary
    line = Text()
    line.append(f"{frame} ", style=accent)

    candidates: list[tuple[str, str]] = []
    if thinking_word:
        candidates.append(("think", thinking_word))
    candidates.append(("timer", _format_duration(elapsed_ms)))
    candidates.append(("tokens", f"↓ {_format_tokens(tokens)} tokens"))

    for drop in range(0, len(candidates) + 1):
        kept = candidates[drop:]
        if kept:
            suffix = Text("(", style=colors.text_dim)
            for index, (kind, text) in enumerate(kept):
                if index:
                    suffix.append(" · ", style=colors.text_dim)
                style = f"italic {colors.text_dim}" if kind == "think" else colors.text_dim
                suffix.append(text, style=style)
            suffix.append(")", style=colors.text_dim)
            # frame(1) + 空格(1) + verb + 空格(1) + 括号
            verb_budget = width - 3 - cell_len(suffix.plain)
        else:
            # 括号内容全部被砍掉：不画空括号，动词独占剩余宽度
            suffix = None
            verb_budget = width - 2  # frame(1) + 空格(1) 后仅剩动词
        if verb_budget >= 2:
            verb_text = Text(_one_line(verb or "Running...", verb_budget), style=accent)
            verb_text.truncate(verb_budget, overflow="ellipsis")  # cell 级截断，兼容中文
            line.append(verb_text)
            if suffix is not None:
                line.append(" ", style=accent)
                line.append(suffix)
            return line
    return line.truncate(max(1, width), overflow="ellipsis")


def _activity_summary_text(summary: ActivitySummary, *, active: bool) -> str:
    parts: list[str] = []
    if summary.thought_duration_ms is not None:
        seconds = max(1, (summary.thought_duration_ms + 999) // 1000)
        parts.append(f"Thought for {seconds}s")

    def append_count(present: str, past: str, count: int, singular: str, plural: str) -> None:
        if count:
            verb = present if active else past
            parts.append(f"{verb} {count} {singular if count == 1 else plural}")

    append_count("searching for", "searched for", summary.search_count, "pattern", "patterns")
    append_count("reading", "read", summary.read_count, "file", "files")
    append_count("listing", "listed", summary.list_count, "directory", "directories")
    append_count("searching the web", "searched the web", summary.web_search_count, "time", "times")
    append_count("fetching", "fetched", summary.web_fetch_count, "page", "pages")
    append_count("running", "ran", summary.shell_count, "shell command", "shell commands")
    return ", ".join(parts) or ("Exploring..." if active else "Explored")


def _one_line(value: str, limit: int) -> str:
    text = " ".join(value.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _structured_diff(entry: TranscriptEntry) -> DiffSet | None:
    if entry.tool_name not in STRUCTURED_DIFF_TOOLS:
        return None
    payload = entry.metadata.get("diff_preview")
    return DiffSet.from_payload(payload) if isinstance(payload, dict) else None


def _completion_window_start(selected: int, total: int, visible: int) -> int:
    """Advance only after selection moves past the last visible completion."""
    if total <= visible:
        return 0
    return min(max(0, selected - visible + 1), total - visible)


def _widget_id(entry_id: str) -> str:
    return "entry-" + "".join(character if character.isalnum() or character in "_-" else "-" for character in entry_id)


def _css_name(value: str) -> str:
    return "".join(character if character.isalnum() or character in "_-" else "-" for character in value) or "none"

"""Live activity, elapsed time and progress formatting."""

from __future__ import annotations

from time import monotonic
from typing import Any

from rich.cells import cell_len
from rich.text import Text
from textual.widgets import Static

from agentlab.tui.palette import SemanticPalette, palette_for
from agentlab.tui.state import ActivitySummary, AgentViewState, AppState, ComposerMode
from agentlab.tui.widgets.common import _one_line

# Claude Code 的 macOS spinner：正序+倒序 12 帧，120ms/帧。活动行统一用它，
# 不再按阶段区分 braille/工作帧 —— 一次会话只有一处动画（左下角活动行）。
CC_FRAMES = ("·", "✢", "✳", "✶", "✻", "✽", "✽", "✻", "✶", "✳", "✢", "·")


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
    return {
        "completed": "✓ Completed",
        "failed": "✗ Failed",
        "cancelled": "⊘ Cancelled",
        "blocked": "Blocked",
        "paused": "Paused",
        "queued": "Waiting",
        "launching": "Launching",
    }.get(phase, "Running")


def _agent_phase_label(agent: AgentViewState) -> str:
    if agent.phase == "completed" and agent.outcome == "partial":
        return "✓ Completed (partial)"
    if agent.phase == "paused":
        return "Paused (resumable)"
    if agent.phase == "blocked":
        return "Blocked (action required)"
    return _phase_label(agent.phase)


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

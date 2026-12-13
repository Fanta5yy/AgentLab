from __future__ import annotations

import pytest

from agentlab.tui.app import AgentLabApp
from agentlab.tui.palette import palette_for
from agentlab.tui.state import AppState, ComposerMode
from agentlab.tui.widgets.activity import (
    CC_FRAMES,
    ActivityPane,
    _compose_activity_line,
    _next_displayed_tokens,
    _stalled_state,
)
from tests.conftest import FakeProvider

# --- _next_displayed_tokens 平滑追帧 ---


@pytest.mark.parametrize(
    ("displayed", "target", "expected"),
    [
        (0, 1000, 50),      # 大缺口：大步逼近
        (0, 6, 3),          # 小缺口：步进 3
        (990, 1000, 993),   # 临近目标：+3 且不超调
        (1000, 1000, 1000), # 已达目标：恒等
        (5000, 0, 0),       # 新 run 回落：target 变小直接返回
        (3, 70, 6),         # gap<70 边界
        (70, 200, 89),      # 70<=gap<200：max(8, 15%)
    ],
)
def test_next_displayed_tokens(displayed: int, target: int, expected: int) -> None:
    assert _next_displayed_tokens(displayed, target) == expected


# --- _stalled_state 卡住检测 ---


@pytest.mark.parametrize(
    ("phase", "last_stream_at", "now", "expected"),
    [
        ("thinking", 0.0, 10.0, False),       # 尚无流式字符：守卫拦截
        ("thinking", 6.0, 10.0, True),        # 流式进行中超 3s
        ("composing", 6.0, 10.0, True),
        ("waiting", 6.0, 10.0, True),
        ("tool", 6.0, 10.0, False),           # 工具执行期不判定卡住
        ("thinking", 9.9, 10.0, False),       # 未超阈值
        ("idle", 6.0, 10.0, False),
    ],
)
def test_stalled_state(phase: str, last_stream_at: float, now: float, expected: bool) -> None:
    assert _stalled_state(phase, last_stream_at, now) == expected


# --- _compose_activity_line 渲染与宽度门控 ---


def _colors():
    return palette_for(AppState())


def test_activity_line_full_width_layout() -> None:
    line = _compose_activity_line(
        colors=_colors(),
        frame="✢",
        verb="Thinking",
        thinking_word="thinking",
        elapsed_ms=12_000,
        tokens=1229,
        width=80,
    )
    assert "✢ Thinking (thinking · 12s · ↓ 1.2k tokens)" in line.plain


def test_activity_line_without_thinking_word() -> None:
    line = _compose_activity_line(
        colors=_colors(),
        frame="·",
        verb="Thought for 3s",
        thinking_word=None,
        elapsed_ms=3_000,
        tokens=6,
        width=80,
    )
    assert "· Thought for 3s (3s · ↓ 6 tokens)" in line.plain
    assert "thinking" not in line.plain


def test_activity_line_drops_tokens_then_timer_on_narrow_widths() -> None:
    colors = _colors()
    # 宽度足够：全段都在
    wide = _compose_activity_line(
        colors=colors, frame="✢", verb="Thinking", thinking_word="thinking", elapsed_ms=0, tokens=0, width=80
    ).plain
    assert "thinking" in wide and "tokens" in wide

    # 宽度收紧：最先丢 thinking
    mid = _compose_activity_line(
        colors=colors, frame="✢", verb="Thinking", thinking_word="thinking", elapsed_ms=0, tokens=0, width=32
    ).plain
    assert "thinking" not in mid
    assert "0s" in mid and "tokens" in mid

    # 再收紧：丢 timer，保留 tokens
    narrow = _compose_activity_line(
        colors=colors, frame="✢", verb="Thinking", thinking_word="thinking", elapsed_ms=0, tokens=0, width=20
    ).plain
    assert "thinking" not in narrow and "0s" not in narrow
    assert "tokens" in narrow
    assert "()" not in narrow

    # 极窄：括号内容全部砍掉，只留动词（ellipsis 截断），不画空括号
    tiny = _compose_activity_line(
        colors=colors, frame="✢", verb="Thinking", thinking_word="thinking", elapsed_ms=0, tokens=0, width=8
    ).plain
    assert "Thinking" not in tiny
    assert "(" not in tiny
    assert tiny.endswith("…")


def test_activity_line_stalled_uses_error_color() -> None:
    line = _compose_activity_line(
        colors=_colors(),
        frame="✢",
        verb="Thinking",
        thinking_word="thinking",
        elapsed_ms=12_000,
        tokens=1229,
        width=80,
        stalled=True,
    )
    assert line.spans and line.spans[0].style == _colors().error


def test_activity_line_default_verb_fallback() -> None:
    line = _compose_activity_line(
        colors=_colors(), frame="·", verb="", thinking_word=None, elapsed_ms=0, tokens=0, width=80
    )
    assert line.plain.startswith("· Running...")
    assert "tokens" in line.plain


# --- widget 集成 ---


@pytest.mark.asyncio
async def test_activity_pane_renders_cc_style_live_line(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr("agentlab.tui.widgets.activity.monotonic", lambda: 10.0)
    for reducer in ("events", "reducers.activity", "reducers.agents"):
        monkeypatch.setattr(f"agentlab.tui.{reducer}.monotonic", lambda: 10.0)
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    async with app.run_test(size=(80, 24)) as pilot:
        await app._on_runtime_event("run_started", {"run_id": "run", "user_text": "inspect"})
        await app._on_runtime_event(
            "thinking_delta", {"run_id": "run", "model_call": 1, "delta": "Tracing runtime events."}
        )
        await app.streaming.flush_all()
        await pilot.pause()

        pane = app.query_one(ActivityPane)
        for _ in range(10):  # 收敛追帧（22 chars / 4 = 5.5 -> round 6）
            pane.sync()

        plain = pane.render().plain
        # 帧来自 CC_FRAMES[int(10.0 / 0.12) % 12]
        assert plain[0] in CC_FRAMES
        assert "thinking" in plain
        assert "0s" in plain
        assert "↓ 6 tokens" in plain

        # 权限等待（APPROVAL 模式）时面板隐藏
        app.state.composer.mode = ComposerMode.APPROVAL
        pane.sync()
        assert pane.render().plain == ""

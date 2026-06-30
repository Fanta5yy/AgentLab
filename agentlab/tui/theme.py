"""Shared Dracula-inspired TUI colors and semantic styles."""

from __future__ import annotations

from rich.theme import Theme


DRACULA_BACKGROUND = "#282A36"
DRACULA_SURFACE = "#2B2E3B"
DRACULA_PANEL = "#313442"
DRACULA_SELECTION = "#44475A"
DRACULA_COMMENT = "#6272A4"
DRACULA_FOREGROUND = "#F8F8F2"
DRACULA_CURRENT_LINE = "#383A59"
DRACULA_CYAN = "#8BE9FD"
DRACULA_GREEN = "#50FA7B"
DRACULA_ORANGE = "#FFB86C"
DRACULA_PINK = "#FF79C6"
DRACULA_PURPLE = "#BD93F9"
DRACULA_RED = "#FF5555"
DRACULA_YELLOW = "#F1FA8C"

STYLE_TEXT = DRACULA_FOREGROUND
STYLE_MUTED = DRACULA_COMMENT
STYLE_BORDER = DRACULA_SELECTION
STYLE_RUNNING = f"bold {DRACULA_CYAN}"
STYLE_INFO = DRACULA_CYAN
STYLE_SUCCESS = DRACULA_GREEN
STYLE_WARNING = DRACULA_ORANGE
STYLE_ERROR = DRACULA_RED
STYLE_PLAN = DRACULA_PURPLE
STYLE_SUBAGENT = DRACULA_PURPLE
STYLE_ACCENT = DRACULA_CYAN
STYLE_HIGHLIGHT = DRACULA_YELLOW

ASSISTANT_MARKDOWN_STYLE = "markdown.paragraph"
ASSISTANT_MARKDOWN_CODE_THEME = "dracula"

RICH_DRACULA_THEME = Theme(
    {
        "markdown.paragraph": DRACULA_FOREGROUND,
        "markdown.h1": f"bold {DRACULA_PURPLE}",
        "markdown.h2": f"bold {DRACULA_CYAN}",
        "markdown.h3": f"bold {DRACULA_PURPLE}",
        "markdown.h4": f"bold {DRACULA_CYAN}",
        "markdown.h5": f"bold {DRACULA_PURPLE}",
        "markdown.h6": f"bold {DRACULA_PURPLE}",
        "markdown.strong": f"bold {DRACULA_YELLOW}",
        "markdown.em": f"italic {DRACULA_FOREGROUND}",
        "markdown.code": DRACULA_GREEN,
        "markdown.s": f"strike {DRACULA_COMMENT}",
        "markdown.item": DRACULA_FOREGROUND,
        "markdown.item.bullet": DRACULA_CYAN,
        "markdown.item.number": DRACULA_CYAN,
        "markdown.block_quote": DRACULA_COMMENT,
        "markdown.hr": DRACULA_COMMENT,
        "markdown.link": f"underline {DRACULA_CYAN}",
        "markdown.link_url": DRACULA_CYAN,
        "markdown.table.border": DRACULA_COMMENT,
        "markdown.table.header": f"bold {DRACULA_PURPLE}",
    }
)


def style_for_status(status: str, *, bold: bool = False) -> str:
    base = {
        "ok": STYLE_SUCCESS,
        "completed": STYLE_SUCCESS,
        "complete": STYLE_SUCCESS,
        "success": STYLE_SUCCESS,
        "running": STYLE_INFO,
        "busy": STYLE_INFO,
        "awaiting_approval": STYLE_WARNING,
        "approval": STYLE_WARNING,
        "blocked": STYLE_WARNING,
        "denied": STYLE_WARNING,
        "cancelled": STYLE_WARNING,
        "paused": STYLE_WARNING,
        "skipped": STYLE_MUTED,
        "error": STYLE_ERROR,
        "failed": STYLE_ERROR,
        "failure": STYLE_ERROR,
        "plan": STYLE_PLAN,
        "subagent": STYLE_SUBAGENT,
        "idle": STYLE_MUTED,
        "requested": STYLE_MUTED,
        "pending": STYLE_MUTED,
        "ready": STYLE_TEXT,
        "in_progress": STYLE_INFO,
    }.get(status, STYLE_MUTED)
    return f"bold {base}" if bold and not base.startswith("bold ") else base

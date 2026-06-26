"""Project-wide defaults."""

from __future__ import annotations

DEFAULT_MODEL = "deepseek-v4-flash"
DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_SESSION_DIR = ".agentlab/sessions"
MAX_TURNS = 12
MAX_TOOL_STEPS = 40
MAX_PARALLEL_READ_TOOLS = 4
TOOL_OUTPUT_LIMIT = 80_000
AUTO_COMPACT_THRESHOLD = 0.75
CONTEXT_WINDOW_CHARS = 120_000

"""Project-wide defaults."""

from __future__ import annotations

DEFAULT_PROVIDER = "openai"
DEFAULT_MODEL = "gpt-5.6-terra"
DEFAULT_BASE_URL = "https://api.deepseek.com"
OPENAI_BASE_URL = "https://api.openai.com/v1"
# Main runs are deliberately open-ended by default.  These legacy values are
# kept only for callers that explicitly opt into the old keyword arguments;
# the runtime no longer imports them as default hard stops.
MAX_MODEL_CALLS = None
MAX_TOOL_STEPS = None
LEGACY_MAX_MODEL_CALLS = 120
LEGACY_MAX_TOOL_STEPS = 240
MAX_PARALLEL_READ_TOOLS = 4
MAX_PARALLEL_SUBAGENTS = 3
MAX_SUBAGENT_DEPTH = 3
MAX_SUBAGENTS = 20
SUBAGENT_MODEL_TIMEOUT_SECONDS = 180
SUBAGENT_TOOL_TIMEOUT_SECONDS = 600
TOOL_OUTPUT_LIMIT = 80_000
AUTO_COMPACT_THRESHOLD = 0.80
CONTEXT_WINDOW_CHARS = 120_000
MODEL_CONTEXT_WINDOW_TOKENS = 800_000
SINGLE_ITEM_TOKEN_LIMIT = 10_000
TOOL_RESULT_TOKEN_LIMIT = 8_000
RESERVED_OUTPUT_TOKENS = 32_000
COMPACT_SUMMARY_RESERVED_TOKENS = 20_000
AUTO_COMPACT_BUFFER_TOKENS = 13_000
WARNING_BUFFER_TOKENS = 20_000
MANUAL_COMPACT_BUFFER_TOKENS = 3_000
# Progress checks are not execution limits.  They are deliberately wide
# backstops for a model/tool loop that is making no durable progress.
MODEL_CALL_SEGMENT = 32
PROGRESS_CHECK_TOOL_STEPS = 128
PROGRESS_CHECK_INTERVAL_SECONDS = 10 * 60
MAX_NO_PROGRESS_WINDOWS = 3
RUN_BACKSTOP_SECONDS = 4 * 60 * 60
MAX_AUTO_BUDGET_CONTINUATIONS = 3
MAX_AUXILIARY_MODEL_CALLS = 24

# Provider retries are shared by the main loop, compaction, verification and
# Goal evaluation.  A retry is an attempt, not another logical model turn.
PROVIDER_RETRY_ATTEMPTS = 4
PROVIDER_RETRY_BASE_SECONDS = 1.0
PROVIDER_RETRY_MAX_SECONDS = 30.0
PROVIDER_RETRY_AFTER_MAX_SECONDS = 60.0

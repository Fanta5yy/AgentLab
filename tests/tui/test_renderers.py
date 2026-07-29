from __future__ import annotations

import json

from agentlab.tui.renderers import PREVIEW_LINE_CHARS, render_fallback, render_shell, render_task, render_web, render_write, tool_activity_summary
from agentlab.tui.state import TranscriptEntry, TranscriptKind


def _entry(
    tool_name: str,
    *,
    arguments: dict | None = None,
    content: str = "",
    metadata: dict | None = None,
    status: str = "ok",
    expanded: bool = False,
) -> TranscriptEntry:
    return TranscriptEntry(
        id=f"tool:{tool_name}",
        kind=TranscriptKind.TOOL,
        tool_name=tool_name,
        arguments=arguments or {},
        content=content,
        metadata=metadata or {},
        status=status,
        expanded=expanded,
    )


def test_task_result_is_semantic_and_collapsed_by_default() -> None:
    tasks = [
        {"id": "task-1", "subject": "Inspect layout", "status": "pending", "schema_version": 2},
        {"id": "task-2", "subject": "Run tests", "status": "pending", "schema_version": 2},
        {"id": "task-3", "subject": "Verify output", "status": "pending", "schema_version": 2},
    ]
    entry = _entry(
        "TaskCreate",
        arguments={"subject": "Inspect layout"},
        content=json.dumps({"tasks": tasks, "task": tasks[0]}),
        metadata={"tasks": tasks, "task": tasks[0]},
    )

    collapsed = render_task(entry)
    assert "Created" in collapsed.title
    assert "3 tasks" in collapsed.label
    assert "schema_version" not in collapsed.body
    assert len(collapsed.preview_lines) == 0

    entry.expanded = True
    expanded = render_task(entry)
    assert "Arguments:" not in expanded.body
    assert "Result:" not in expanded.body
    assert "Inspect layout · pending" in expanded.body
    assert "schema_version" not in expanded.body


def test_fallback_hides_structured_payload_until_expanded() -> None:
    entry = _entry(
        "custom_tool",
        arguments={"command": "pytest", "payload": {"secret": "long detail"}},
        content="result",
    )

    collapsed = render_fallback(entry)
    assert collapsed.argument == "pytest"
    assert "secret" not in collapsed.body
    assert "long detail" not in collapsed.body

    entry.expanded = True
    expanded = render_fallback(entry)
    assert expanded.body == "Output:\n  result"
    assert "payload" not in expanded.body
    assert "long detail" not in expanded.body


def test_expanded_shell_uses_bounded_semantic_output() -> None:
    entry = _entry(
        "Bash",
        arguments={"command": "pytest"},
        metadata={"exit_code": 0, "duration_ms": 2200},
        content="\n".join(f"line {index}" for index in range(12)),
        expanded=True,
    )

    presentation = render_shell(entry)

    assert "Exit status: 0" in presentation.body
    assert "Duration: 2s" in presentation.body
    assert "Output:" in presentation.body
    assert "line 0" in presentation.body
    assert "line 11" in presentation.body
    assert "... 4 lines omitted ..." in presentation.body
    assert "line 5" not in presentation.body


def test_error_preview_is_bounded_even_for_one_line_json() -> None:
    entry = _entry(
        "TaskCreate",
        arguments={"subject": "Create tasks"},
        content=json.dumps({"error": "x" * 1000}),
        status="error",
    )

    presentation = render_task(entry)
    assert presentation.preview_lines
    assert all(len(line) <= PREVIEW_LINE_CHARS for line in presentation.preview_lines)
    assert "..." in presentation.preview_lines[0]


def test_web_renderer_shows_cache_and_actionable_failure_reason() -> None:
    entry = _entry(
        "web_fetch",
        arguments={"url": "https://docs.example/page"},
        content="web_fetch failed for https://docs.example/page: Request timed out",
        metadata={"host": "docs.example", "provider": "direct_http", "error_type": "timeout", "web_duration_ms": 1200},
        status="error",
        expanded=True,
    )
    failed = render_web(entry)
    assert "timed out" in failed.title
    assert "retry later" in failed.chip
    assert "Host: docs.example" in failed.body
    assert "Next:" in failed.body

    entry.status = "ok"
    entry.metadata = {"host": "docs.example", "provider": "direct_http", "cache_hit": True, "web_duration_ms": 1200}
    cached = render_web(entry)
    assert "cache hit" in cached.chip


def test_streaming_shell_chunk_is_rendered_without_hashing_progress_dict() -> None:
    entry = _entry(
        "Bash",
        arguments={"command": "ls -la"},
        metadata={"progress": {"channel": "stdout", "chunk": "total 16"}},
        status="running",
    )
    entry.streaming = True

    presentation = render_shell(entry)

    assert presentation.preview_lines == ("total 16",)


def test_legacy_raw_write_patch_keeps_generic_detail_fallback() -> None:
    entry = _entry(
        "apply_patch",
        metadata={"diff_preview": {"diff": "--- a/file.py\n+++ b/file.py\n-old\n+new"}},
        expanded=True,
    )

    presentation = render_write(entry)

    assert "Changes:" in presentation.body
    assert "+new" in presentation.body


def test_live_tool_activity_uses_renderer_targets_and_semantic_verbs() -> None:
    cases = [
        ("read_file", {"file_path": "README.md"}, "Reading README.md..."),
        ("web_search", {"query": "Textual layout"}, "Searching the web Textual layout..."),
        ("Bash", {"command": "uv run pytest -q"}, "Running command uv run pytest -q..."),
        ("apply_patch", {"path": "agentlab/tui/events.py"}, "Applying patch agentlab/tui/events.py..."),
        ("mcp_call_tool", {"server": "docs", "tool": "search"}, "Calling MCP tool MCP/docs..."),
        ("custom_tool", {"command": "check"}, "Running custom_tool check..."),
    ]
    for tool_name, arguments, expected in cases:
        entry = _entry(tool_name, arguments=arguments, status="running")
        entry.streaming = True
        assert tool_activity_summary(entry) == expected

    approval = _entry("Bash", arguments={"command": "rm -rf build"}, status="awaiting_approval")
    approval.streaming = True
    assert tool_activity_summary(approval) == "Waiting for approval..."

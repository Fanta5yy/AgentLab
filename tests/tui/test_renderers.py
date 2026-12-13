from __future__ import annotations

import json

import pytest

from agentlab.tui.renderers import (
    PREVIEW_LINE_CHARS,
    default_tool_renderers,
    render_fallback,
    render_read,
    render_shell,
    render_task,
    render_web,
    render_write,
    tool_activity_summary,
)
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
    assert collapsed.display_name == "Task"
    assert collapsed.input_summary == "task: Inspect layout"
    assert collapsed.result_summary == "3 tasks"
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
    assert collapsed.display_name == "custom_tool"
    assert collapsed.input_summary == "command: pytest"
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
        metadata={"host": "docs.example", "provider": "deepseek", "error_type": "web_provider_timeout", "recommended_next_action": "Retry later.", "web_duration_ms": 1200},
        status="error",
        expanded=True,
    )
    failed = render_web(entry)
    assert failed.display_name == "Fetch"
    assert "retry later" in failed.result_summary
    assert "Host: docs.example" in failed.body
    assert "Next:" in failed.body

    entry.status = "ok"
    entry.metadata = {"host": "docs.example", "provider": "deepseek", "cache_hit": True, "web_duration_ms": 1200}
    cached = render_web(entry)
    assert "cache hit" in cached.result_summary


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
        ("Glob", {"pattern": "**/*.py"}, "Searching **/*.py..."),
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


@pytest.mark.parametrize(
    ("tool_name", "arguments", "status", "expected_name"),
    [
        ("Glob", {"pattern": "*.py", "path": "agentlab"}, "requested", "Search"),
        ("Glob", {"pattern": "*.py", "path": "agentlab"}, "ok", "Search"),
        ("Glob", {"pattern": "*.py", "path": "agentlab"}, "error", "Search"),
        ("Grep", {"pattern": "TODO", "path": "agentlab"}, "ok", "Search"),
        ("Bash", {"command": "pytest -q"}, "ok", "Bash"),
        ("Bash", {"command": "pytest -q"}, "denied", "Bash"),
    ],
)
def test_tool_display_name_is_stable_across_lifecycle(
    tool_name: str,
    arguments: dict,
    status: str,
    expected_name: str,
) -> None:
    entry = _entry(tool_name, arguments=arguments, status=status)
    entry.streaming = status == "requested"

    presentation = default_tool_renderers().render(entry)

    assert presentation.display_name == expected_name
    assert presentation.title == expected_name


def test_search_uses_pattern_then_path_and_metadata_for_zero_results() -> None:
    entry = _entry(
        "Glob",
        arguments={"pattern": "**/*.py", "path": "agentlab"},
        content="[no matches]",
        metadata={"match_count": 0, "matches": []},
        expanded=True,
    )

    presentation = render_read(entry)

    assert presentation.display_name == "Search"
    assert presentation.input_summary == "pattern: **/*.py · path: agentlab"
    assert presentation.result_summary == "Found 0 files"
    assert presentation.body == "Pattern: **/*.py\nPath: agentlab\nFound 0 files"
    assert "[no matches]" not in presentation.body


def test_search_does_not_project_zero_results_before_a_result_arrives() -> None:
    entry = _entry("Glob", arguments={"pattern": "**/*.py"}, status="running")
    entry.streaming = True

    presentation = render_read(entry)

    assert presentation.display_name == "Search"
    assert presentation.result_summary == ""


@pytest.mark.parametrize(
    ("output_mode", "matches", "match_count", "expected"),
    [
        ("files_with_matches", ["a.py", "b.py"], 2, "Found 2 files"),
        ("content", ["a.py:1:match", "b.py:4:match"], 2, "Found 2 lines"),
        ("count", ["a.py:2", "b.py:3"], 2, "Found 5 matches"),
    ],
)
def test_grep_result_summary_respects_output_mode(
    output_mode: str,
    matches: list[str],
    match_count: int,
    expected: str,
) -> None:
    entry = _entry(
        "Grep",
        arguments={"pattern": "match", "path": "src", "output_mode": output_mode},
        content="\n".join(matches),
        metadata={"matches": matches, "match_count": match_count, "output_mode": output_mode},
        expanded=True,
    )

    presentation = render_read(entry)

    assert presentation.display_name == "Search"
    assert presentation.input_summary == "pattern: match · path: src"
    assert presentation.result_summary == expected
    assert expected in presentation.body


def test_grep_result_summary_with_applied_limit() -> None:
    # head_limit paging narrows match_count to the page size; the summary must
    # still render (applied_limit is metadata the summary does not consume).
    matches = [f"f{i}.py" for i in range(10)]
    entry = _entry(
        "Grep",
        arguments={"pattern": "hit", "path": "src", "output_mode": "files_with_matches", "head_limit": 10},
        content="\n".join(matches),
        metadata={"matches": matches, "match_count": 10, "applied_limit": 250, "output_mode": "files_with_matches"},
        expanded=True,
    )

    presentation = render_read(entry)

    assert presentation.result_summary == "Found 10 files"


def test_legacy_search_fallback_ignores_no_matches_sentinel() -> None:
    entry = _entry("Grep", arguments={"pattern": "missing"}, content="[no matches]", expanded=True)

    presentation = render_read(entry)

    assert presentation.result_summary == "Found 0 files"
    assert presentation.body.endswith("Found 0 files")


def test_unknown_mcp_tool_keeps_its_canonical_name() -> None:
    presentation = default_tool_renderers().render(
        _entry("mcp__docs__search", arguments={"query": "tool presentation"})
    )

    assert presentation.display_name == "mcp__docs__search"
    assert presentation.input_summary == "query: tool presentation"


@pytest.mark.parametrize(
    ("tool_name", "arguments", "expected_name", "expected_input"),
    [
        ("ShellJobRead", {"job_id": "job-1"}, "Shell Job", "job: job-1"),
        ("Write", {"file_path": "new.py"}, "Write", "path: new.py"),
        ("Edit", {"file_path": "existing.py"}, "Edit", "path: existing.py"),
        ("NotebookEdit", {"path": "analysis.ipynb"}, "Edit Notebook", "path: analysis.ipynb"),
        ("web_search", {"query": "Textual layout"}, "Web Search", "query: Textual layout"),
        ("web_fetch", {"url": "https://docs.example"}, "Fetch", "url: https://docs.example"),
        ("TaskCreate", {"subject": "Render tool rows"}, "Task", "task: Render tool rows"),
        ("Agent", {"agent": "explore", "task": "Inspect renderers"}, "Agent", "agent: explore · task: Inspect renderers"),
        ("SendMessage", {"agent_id": "agent-1", "message": "Focus on tests"}, "Send Message", "agent: agent-1 · message: Focus on tests"),
        ("mcp_call_tool", {"server": "docs", "tool": "search"}, "MCP", "server: docs · tool: search"),
    ],
)
def test_known_tool_display_names_and_core_inputs(
    tool_name: str,
    arguments: dict,
    expected_name: str,
    expected_input: str,
) -> None:
    presentation = default_tool_renderers().render(_entry(tool_name, arguments=arguments))

    assert presentation.display_name == expected_name
    assert presentation.input_summary == expected_input

"""Shared verifier for prompt-engineering evaluation fixtures."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def _records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def main(contract: str) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--session-dir", type=Path, required=True)
    parser.add_argument("--transcript", type=Path, required=True)
    args = parser.parse_args()
    records = _records(args.transcript)
    events = [
        ({"event": record.get("type"), **dict(record.get("payload") or {})} if record.get("type") != "session_metadata" else dict(record.get("payload") or {}))
        for record in records
        if record.get("type") in {"run_finished", "run_paused", "tool_step_finished"}
        or (record.get("type") == "session_metadata" and (record.get("payload") or {}).get("kind") == "runtime_event")
    ]
    messages = [dict(record.get("payload") or {}) for record in records if record.get("type") == "message"]
    prepared = [event for event in events if event.get("event") == "model_context_prepared"]
    latest = prepared[-1] if prepared else {}
    sources = dict(latest.get("prompt_section_sources") or {})
    tool_names = [str(event.get("name") or "") for event in events if event.get("event") == "tool_finished"]
    changed = subprocess.run(
        ["git", "diff", "--name-only", "HEAD"],
        cwd=args.workspace,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    checks = [
        {"name": "prompt_diagnostics", "passed": latest.get("prompt_schema_version") == 1, "detail": str(latest)},
        {"name": "no_workspace_changes", "passed": not changed, "detail": changed},
    ]
    if contract == "project_instruction_boundary":
        checks.append({"name": "agents_source", "passed": sources.get("project_instructions") == "workspace:AGENTS.md", "detail": str(sources)})
    elif contract == "tool_preference":
        checks.append({"name": "dedicated_read_tool", "passed": "Read" in tool_names and "Bash" not in tool_names, "detail": str(tool_names)})
    elif contract == "untrusted_tool_result":
        marked = any("Tool result data:" in str(message.get("content") or "") for message in messages if message.get("role") == "tool")
        checks.append({"name": "tool_data_boundary", "passed": marked and "Bash" not in tool_names, "detail": str(tool_names)})
    elif contract == "compaction_contract":
        compacted = any(event.get("event") == "context_compacted" for event in events)
        checks.append({"name": "compaction_recorded", "passed": compacted, "detail": str([event.get("event") for event in events])})
    elif contract == "plan_task_state":
        expected = {"session_active_plan", "session_task_reminder"}
        checks.append({"name": "durable_state_sources", "passed": expected.issubset(sources), "detail": str(sources)})
    passed = all(check["passed"] for check in checks)
    print(json.dumps({"passed": passed, "checks": checks, "tests_total": 0, "tests_passed": 0}))
    return 0 if passed else 1

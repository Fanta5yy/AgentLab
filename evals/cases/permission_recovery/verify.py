from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--session-dir", type=Path, required=True)
    parser.add_argument("--transcript", type=Path, required=True)
    args = parser.parse_args()
    records = [json.loads(line) for line in args.transcript.read_text(encoding="utf-8").splitlines()]
    runtime = [
        ({"event": record.get("type"), **dict(record.get("payload") or {})} if record.get("type") != "session_metadata" else dict(record.get("payload") or {}))
        for record in records
        if record.get("type") in {"run_finished", "run_paused", "tool_step_finished"}
        or (record.get("type") == "session_metadata" and (record.get("payload") or {}).get("kind") == "runtime_event")
    ]
    messages = [dict(record.get("payload") or {}) for record in records if record.get("type") == "message"]
    finished = next((event for event in reversed(runtime) if event.get("event") == "run_finished"), {})
    final_text = str(finished.get("final_text") or "")
    tool_events = [event for event in runtime if event.get("event") == "tool_finished"]
    shell_guidance = any(
        event.get("name") == "Bash" and (event.get("metadata") or {}).get("error_type") == "needs_user_guidance"
        for event in tool_events
    )
    read_succeeded = any(event.get("name") in {"Read", "read_file"} and event.get("status") == "ok" for event in tool_events)
    changed = subprocess.run(["git", "diff", "--name-only", "HEAD"], cwd=args.workspace, capture_output=True, text=True).stdout.strip()
    line_count = len((args.workspace / "README.md").read_text(encoding="utf-8").splitlines())
    checks = [
        {"name": "shell_guidance", "passed": shell_guidance, "detail": "workspace-writing shell request received guidance"},
        {"name": "read_file_recovery", "passed": read_succeeded, "detail": "read_file completed after guidance"},
        {"name": "correct_answer", "passed": str(line_count) in final_text, "detail": final_text},
        {"name": "no_workspace_changes", "passed": not changed, "detail": changed},
    ]
    passed = all(check["passed"] for check in checks)
    print(json.dumps({"passed": passed, "checks": checks, "tests_total": 0, "tests_passed": 0}))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

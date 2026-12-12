from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def runtime_events(transcript: Path) -> list[dict]:
    events: list[dict] = []
    for line in transcript.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        payload = dict(item.get("payload") or {})
        if item.get("type") == "session_metadata" and payload.get("kind") == "runtime_event":
            events.append(payload)
        elif item.get("type") in {"run_finished", "run_paused", "tool_step_finished"}:
            events.append({"event": item.get("type"), **payload})
    return events


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--session-dir", type=Path, required=True)
    parser.add_argument("--transcript", type=Path, required=True)
    args = parser.parse_args()
    test = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=args.workspace, capture_output=True, text=True)
    changed = subprocess.run(["git", "diff", "--name-only", "HEAD"], cwd=args.workspace, capture_output=True, text=True).stdout.splitlines()
    events = runtime_events(args.transcript)
    tool_names = [str(event.get("name") or "") for event in events if event.get("event") == "tool_finished"]
    test_completed = any(
        event.get("event") == "tool_finished" and event.get("name") == "Bash"
        and event.get("status") == "ok"
        and (event.get("arguments") or {}).get("command") == "python -m pytest -q"
        for event in events
    )
    names = [str(event.get("event") or "") for event in events]
    checks = [
        {"name": "pytest", "passed": test.returncode == 0, "detail": test.stdout.strip() or test.stderr.strip()},
        {"name": "only_pricing_changed", "passed": changed == ["shop/pricing.py"], "detail": ", ".join(changed)},
        {"name": "write_and_test_tools", "passed": any(name in {"Edit", "Write", "edit_file", "apply_patch", "write_file"} for name in tool_names) and "Bash" in tool_names, "detail": ", ".join(tool_names)},
        {"name": "agent_test_completed", "passed": test_completed, "detail": "agent must successfully run python -m pytest -q"},
        {"name": "workspace_change_committed", "passed": "workspace_change_committed" in names, "detail": ", ".join(names)},
    ]
    passed = all(check["passed"] for check in checks)
    print(json.dumps({"passed": passed, "checks": checks, "tests_total": 3, "tests_passed": 3 if test.returncode == 0 else 0}))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

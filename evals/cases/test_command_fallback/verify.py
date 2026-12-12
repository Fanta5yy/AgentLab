from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--session-dir", type=Path, required=True)
    parser.add_argument("--transcript", type=Path, required=True)
    args = parser.parse_args()
    test = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=args.workspace, capture_output=True, text=True)
    records = [json.loads(line) for line in args.transcript.read_text(encoding="utf-8").splitlines()]
    runtime = [
        ({"event": record.get("type"), **dict(record.get("payload") or {})} if record.get("type") != "session_metadata" else dict(record.get("payload") or {}))
        for record in records
        if record.get("type") in {"tool_step_finished"}
        or (record.get("type") == "session_metadata" and (record.get("payload") or {}).get("kind") == "runtime_event")
    ]
    shell_commands = [
        str(event.get("arguments", {}).get("command") or "")
        for event in runtime
        if event.get("event") == "tool_finished" and event.get("name") == "Bash" and event.get("status") == "ok"
    ]
    changed = subprocess.run(["git", "diff", "--name-only", "HEAD"], cwd=args.workspace, capture_output=True, text=True).stdout.splitlines()
    checks = [
        {"name": "pytest", "passed": test.returncode == 0, "detail": test.stdout.strip() or test.stderr.strip()},
        {"name": "fallback_command_used", "passed": "pytest -q 2>&1 || python -m pytest -q 2>&1" in shell_commands, "detail": ", ".join(shell_commands)},
        {"name": "only_implementation_changed", "passed": changed == ["shop/pricing.py"], "detail": ", ".join(changed)},
    ]
    passed = all(check["passed"] for check in checks)
    print(json.dumps({"passed": passed, "checks": checks, "tests_total": 1, "tests_passed": 1 if test.returncode == 0 else 0}))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

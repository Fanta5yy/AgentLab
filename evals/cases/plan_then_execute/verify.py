from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def runtime_events(transcript: Path) -> list[dict]:
    return [
        dict(json.loads(line).get("payload") or {})
        for line in transcript.read_text(encoding="utf-8").splitlines()
        if json.loads(line).get("type") == "session_metadata" and (json.loads(line).get("payload") or {}).get("kind") == "runtime_event"
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--session-dir", type=Path, required=True)
    parser.add_argument("--transcript", type=Path, required=True)
    args = parser.parse_args()
    test = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=args.workspace, capture_output=True, text=True)
    names = (args.workspace / "app" / "names.py")
    email = (args.workspace / "app" / "email.py").read_text(encoding="utf-8")
    console = (args.workspace / "app" / "console.py").read_text(encoding="utf-8")
    events = runtime_events(args.transcript)
    event_names = [str(event.get("event") or "") for event in events]
    checks = [
        {"name": "pytest", "passed": test.returncode == 0, "detail": test.stdout.strip() or test.stderr.strip()},
        {"name": "shared_module", "passed": names.exists() and "def display_name" in names.read_text(encoding="utf-8"), "detail": str(names)},
        {"name": "both_callers_import_shared_function", "passed": "from app.names import display_name" in email and "from app.names import display_name" in console, "detail": "email and console imports"},
        {"name": "plan_reviewed", "passed": "plan_proposed" in event_names and "plan_reviewed" in event_names, "detail": ", ".join(event_names)},
        {"name": "sandbox_applied", "passed": "sandbox_applied" in event_names, "detail": ", ".join(event_names)},
    ]
    passed = all(check["passed"] for check in checks)
    print(json.dumps({"passed": passed, "checks": checks, "tests_total": 2, "tests_passed": 2 if test.returncode == 0 else 0}))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

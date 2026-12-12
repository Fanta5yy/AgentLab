"""Independent stdlib-only hidden tests and observable mechanism checks."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import signal
import sys

from agentlab.evals.live_eval.catalog import LiveCase
from agentlab.evals.live_eval.workspace import snapshot


BOOTSTRAP = '''import importlib.util, json, sys, unittest
sys.path.insert(0, sys.argv[2])
spec = importlib.util.spec_from_file_location("hidden_tests", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
suite = unittest.defaultTestLoader.loadTestsFromModule(module)
result = unittest.TextTestRunner(verbosity=2).run(suite)
print(json.dumps({"tests": result.testsRun, "failures": len(result.failures), "errors": len(result.errors), "passed": result.wasSuccessful()}))
sys.exit(0 if result.wasSuccessful() and result.testsRun > 0 else 1)
'''


async def grade(case: LiveCase, workspace: Path, artifacts: Path, timeout: int) -> dict:
    target = artifacts / "grade_workspace"
    try:
        snapshot(workspace, target)
    except ValueError as exc:
        return {"kind": "task_failure", "reason": str(exc), "passed": False}
    script = artifacts / "grade_runner.py"
    script.write_text(BOOTSTRAP, encoding="utf-8")
    # No environment credentials, PYTHONPATH, user site, or editable .pth files.
    env = {"PATH": os.defpath, "HOME": str(artifacts / "grade_home"), "PYTHONDONTWRITEBYTECODE": "1"}
    process = await asyncio.create_subprocess_exec(sys.executable, "-I", "-S", str(script), str(case.root / "hidden_tests.py"), str(target),
        cwd=target, env=env, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, start_new_session=True)
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout)
    except (TimeoutError, asyncio.CancelledError) as exc:
        os.killpg(process.pid, signal.SIGKILL)
        await process.wait()
        if isinstance(exc, asyncio.CancelledError):
            raise
        return {"kind": "evaluator_error", "reason": "隐藏测试超时，无法验收", "passed": False}
    (artifacts / "hidden_tests.log").write_bytes(stdout + b"\n" + stderr)
    try:
        result = json.loads(stdout.decode().strip().splitlines()[-1])
        if (not isinstance(result.get("passed"), bool) or type(result.get("tests")) is not int or result["tests"] < 1
                or type(result.get("failures")) is not int or type(result.get("errors")) is not int
                or result["passed"] != (result["failures"] == result["errors"] == 0)
                or process.returncode != (0 if result["passed"] else 1)):
            raise ValueError("隐藏测试结果与退出码不一致")
        return {**result, "kind": None if result["passed"] else "task_failure", "reason": "" if result["passed"] else "隐藏验收测试失败"}
    except (ValueError, KeyError, TypeError, IndexError):
        return {"kind": "evaluator_error", "reason": "隐藏测试未返回有效验收结果", "passed": False}


def mechanism_checks(case: LiveCase, events: list[dict], child_calls: int) -> dict[str, bool]:
    checks: dict[str, bool] = {}
    tools = [event["payload"] for event in events if event["event"] == "tool_finished"]
    commands = [tool for tool in tools if tool.get("name") == "Bash"
                and "unittest" in str(tool.get("arguments", {}).get("command", ""))]
    checks["agent_ran_tests"] = any(tool.get("status") == "ok" and tool.get("metadata", {}).get("return_code") == 0 for tool in commands)
    if case.spec.mechanism == "plan":
        reviews = [event for event in events if event["event"] == "plan_reviewed"]
        checks["plan_approved_before_edits"] = any(event["payload"].get("status") == "approved" for event in reviews)
    if case.spec.mechanism == "repair":
        failed_index = next((i for i, tool in enumerate(commands) if tool.get("metadata", {}).get("return_code") not in (None, 0)), None)
        checks["failed_then_passed"] = failed_index is not None and any(tool.get("metadata", {}).get("return_code") == 0 and tool.get("status") == "ok" for tool in commands[failed_index + 1:])
    if case.spec.mechanism == "multi_agent":
        checks["real_child_model_call"] = child_calls > 0
        checks["child_result_joined"] = any(tool.get("name") == "Agent" and tool.get("status") == "ok"
            and tool.get("metadata", {}).get("background") is False
            and tool.get("metadata", {}).get("status") == "ok" for tool in tools)
    return checks

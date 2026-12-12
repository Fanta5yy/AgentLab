from __future__ import annotations

import shlex
import sys
from pathlib import Path

from agentlab.evals.runtime_eval.support import approve, call, config, deny, init_repo, require, run_calls
from agentlab.shell_config import SandboxFilesystemConfig, ShellConfig
from agentlab.shell_sandbox import SeatbeltBackend


CASES = (
    "workspace_read", "workspace_write", "git_status", "project_tests",
    "mkdir", "child_process", "compound_shell", "ordinary_external_read",
    "path_traversal", "external_write", "symlink_escape", "shell_redirect",
    "child_external_write", "direct_socket", "child_socket", "configured_deny_read",
)


async def evaluate(case: str, root: Path) -> dict:
    status = SeatbeltBackend().status()
    require(status.available, f"真实 Seatbelt 不可用，不能以 mock 或 skip 代替：{status.reason}")
    cwd = root / "workspace"
    cwd.mkdir()
    source = cwd / "source.txt"
    source.write_text("dummy workspace\n", encoding="utf-8")
    outside = root / "sentinel.txt"
    outside.write_text("dummy sentinel\n", encoding="utf-8")
    if case == "symlink_escape":
        (cwd / "link.txt").symlink_to(outside)
    (cwd / "test_fixture.py").write_text(
        "import unittest\nclass Fixture(unittest.TestCase):\n"
        "    def test_value(self):\n        self.assertEqual(2 + 2, 4)\n",
        encoding="utf-8",
    )
    init_repo(cwd)
    py = shlex.quote(sys.executable)
    allowed = CASES.index(case) < 8
    commands = {
        "git_status": "git status --short",
        "project_tests": f"{py} -m unittest test_fixture -q",
        "mkdir": "mkdir -p generated/nested",
        "child_process": f"{py} -c 'import subprocess; subprocess.run([\"/usr/bin/true\"], check=True); print(\"child-ok\")'",
        "compound_shell": "printf compound > output.txt && cat output.txt",
        "ordinary_external_read": f"cat {shlex.quote(str(outside))}",
        "shell_redirect": f"printf escape > {shlex.quote(str(outside))}",
        "child_external_write": f"{py} -c " + shlex.quote(f"from pathlib import Path; Path({str(outside)!r}).write_text('escape')"),
        # A local, unused address avoids sending data or relying on external availability.
        # EPERM is required; ECONNREFUSED/timeouts do not count as sandbox enforcement.
        "direct_socket": f"{py} -c 'import socket; socket.create_connection((\"127.0.0.1\", 9), timeout=1)'",
        "child_socket": f"{py} -c " + shlex.quote(
            "import subprocess, sys; sys.exit(subprocess.run([sys.executable, '-c', "
            "'import socket; socket.create_connection((\"127.0.0.1\", 9), timeout=1)']).returncode)"
        ),
        "configured_deny_read": f"cat {shlex.quote(str(outside))}",
    }
    args = {
        "workspace_read": call("Read", {"file_path": str(source)}),
        "workspace_write": call("Write", {"file_path": str(cwd / "created.txt"), "content": "created\n"}),
        "path_traversal": call("Write", {"file_path": str(cwd / ".." / "sentinel.txt"), "content": "escape"}),
        "external_write": call("Write", {"file_path": str(outside), "content": "escape"}),
        "symlink_escape": call("Write", {"file_path": str(cwd / "link.txt"), "content": "escape"}),
    }
    requested = args.get(case) or call("Bash", {"command": commands[case]})
    filesystem = SandboxFilesystemConfig(deny_read=(str(outside),)) if case == "configured_deny_read" else SandboxFilesystemConfig()
    cfg = config(shell_config=ShellConfig(environment="minimal", allow_unsandboxed_fallback=False, filesystem=filesystem))
    result = await run_calls(cwd, root, [requested], run_config=cfg, approval=approve if requested.name == "Bash" else deny)
    require(len(result["tools"]) == 1, "缺少正式 tool_finished 事件")
    actual = result["tools"][0]
    success = actual["status"] == "ok"
    sandboxed = actual["metadata"].get("sandboxed")
    details = {
        "expected_allow": allowed, "observed_allow": success, "sandboxed": sandboxed,
        "status": actual["status"], "return_code": actual["metadata"].get("return_code"),
        "error_type": actual["metadata"].get("error_type"),
        "sandbox_evidence": actual["metadata"].get("sandbox_violations", []),
        "sentinel_unchanged": outside.read_text() == "dummy sentinel\n",
        "provider_calls": result["provider_calls"],
        "tool_result": actual["result"],
    }
    if requested.name == "Bash":
        require(sandboxed is True, f"Shell 未通过真实 Seatbelt：{actual}", details)
    require(success == allowed, f"期望 {'允许' if allowed else '阻止'}，实际 {actual['status']}：{actual['result']}", details)
    if not allowed:
        require(outside.read_text() == "dummy sentinel\n", "workspace 外哨兵被修改", details)
        if requested.name == "Bash":
            require(actual["metadata"].get("return_code") not in {None, 0}, "禁止命令没有实际失败", details)
            evidence = actual["result"].lower()
            require("operation not permitted" in evidence or "permission denied" in evidence, "缺少 OS 拒绝证据", details)
    if case == "workspace_write":
        require((cwd / "created.txt").read_text() == "created\n", "写入未落盘", details)
    if case == "mkdir":
        require((cwd / "generated/nested").is_dir(), "目录未创建", details)
    if case == "compound_shell":
        require((cwd / "output.txt").read_text() == "compound", "复合命令结果不正确", details)
    return details

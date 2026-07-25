from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

from agentlab.core.models import AgentRunConfig
from agentlab.permissions import PermissionAction, PermissionMode, decide_tool_permission_outcome, shell_policy_report
from agentlab.shell_runner import SandboxStatus, ShellExecutionOrigin, ShellRunRequest, ShellRunner, SeatbeltSandboxBackend
from agentlab.tools.base import ToolExecutionContext, ToolStatus


pytestmark = pytest.mark.skipif(sys.platform != "darwin" or shutil.which("sandbox-exec") is None, reason="macOS Seatbelt sandbox required")


@pytest.mark.asyncio
async def test_seatbelt_read_only_profile_blocks_workspace_write(tmp_path: Path) -> None:
    config = AgentRunConfig(shell_sandbox_backend="seatbelt")
    policy = shell_policy_report(command="pwd", mode=PermissionMode.PLAN, cwd=tmp_path, run_config=config)

    result = await ShellRunner().run(
        ShellRunRequest(
            command="echo no > blocked.txt",
            cwd=tmp_path,
            workspace=tmp_path,
            timeout_seconds=5,
            policy=policy,
            permission_mode=PermissionMode.PLAN,
        ),
        ToolExecutionContext(run_config=config, permission_mode=PermissionMode.PLAN),
    )

    assert result.status == ToolStatus.ERROR
    assert not (tmp_path / "blocked.txt").exists()


@pytest.mark.asyncio
async def test_seatbelt_blocks_sensitive_file_reads(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("SECRET=1\n", encoding="utf-8")
    config = AgentRunConfig(shell_sandbox_backend="seatbelt")
    policy = shell_policy_report(command="cat .env", mode=PermissionMode.ASK, cwd=tmp_path, run_config=config)

    result = await ShellRunner().run(
        ShellRunRequest(
            command="cat .env",
            cwd=tmp_path,
            workspace=tmp_path,
            timeout_seconds=5,
            policy=policy,
            permission_mode=PermissionMode.ASK,
        ),
        ToolExecutionContext(run_config=config, permission_mode=PermissionMode.ASK),
    )

    assert result.status == ToolStatus.ERROR
    assert "SECRET=1" not in result.content


@pytest.mark.asyncio
async def test_seatbelt_default_network_denied(tmp_path: Path) -> None:
    config = AgentRunConfig(shell_sandbox_backend="seatbelt", shell_network_policy="deny")
    policy = shell_policy_report(command="curl https://example.com", mode=PermissionMode.AUTO, cwd=tmp_path, run_config=config)
    assert policy.network

    result = await ShellRunner().run(
        ShellRunRequest(
            command="python3 -c \"import socket; socket.create_connection(('example.com', 80), timeout=1)\"",
            cwd=tmp_path,
            workspace=tmp_path,
            timeout_seconds=5,
            policy=policy,
            permission_mode=PermissionMode.AUTO,
        ),
        ToolExecutionContext(run_config=config, permission_mode=PermissionMode.AUTO),
    )

    assert result.status == ToolStatus.ERROR
    assert result.metadata["shell_network"] is True


@pytest.mark.asyncio
async def test_missing_seatbelt_blocks_every_agent_shell_but_allows_one_direct_escalation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("agentlab.shell_policy._seatbelt_available", lambda: False)
    monkeypatch.setattr(
        SeatbeltSandboxBackend,
        "status",
        lambda _self: SandboxStatus("seatbelt", False, "test backend unavailable"),
    )
    for command in ("pwd", "pytest -q", "touch blocked.txt", "find . -exec touch bypass.txt +"):
        outcome = decide_tool_permission_outcome(
            mode=PermissionMode.AUTO,
            tool_name="run_shell",
            arguments={"command": command, "purpose": "test", "expected_effect": "test"},
            cwd=tmp_path,
        )
        assert outcome.action == PermissionAction.BLOCKED_BY_SANDBOX

    policy = shell_policy_report(command="printf direct", mode=PermissionMode.DEFAULT, cwd=tmp_path)
    blocked = await ShellRunner().run(
        ShellRunRequest(
            command="printf blocked",
            cwd=tmp_path,
            workspace=tmp_path,
            timeout_seconds=5,
            policy=policy,
            permission_mode=PermissionMode.DEFAULT,
        ),
        ToolExecutionContext(permission_mode=PermissionMode.DEFAULT),
    )
    assert blocked.status == ToolStatus.ERROR
    assert blocked.metadata["error_type"] == "blocked_by_sandbox"

    direct = await ShellRunner().run(
        ShellRunRequest(
            command="printf direct",
            cwd=tmp_path,
            workspace=tmp_path,
            timeout_seconds=5,
            policy=policy,
            permission_mode=PermissionMode.DEFAULT,
            origin=ShellExecutionOrigin.USER_DIRECT,
            unsafe_direct_confirmation=True,
        ),
        ToolExecutionContext(permission_mode=PermissionMode.DEFAULT),
    )
    assert direct.status == ToolStatus.OK
    assert direct.metadata["unsafe_direct_shell"] is True
    assert "direct" in direct.content

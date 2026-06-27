from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

from agentlab.core.models import AgentRunConfig
from agentlab.permissions import PermissionMode, shell_policy_report
from agentlab.shell_runner import ShellRunRequest, ShellRunner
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
    policy = shell_policy_report(command="cat .env", mode=PermissionMode.DEFAULT, cwd=tmp_path, run_config=config)

    result = await ShellRunner().run(
        ShellRunRequest(
            command="cat .env",
            cwd=tmp_path,
            workspace=tmp_path,
            timeout_seconds=5,
            policy=policy,
            permission_mode=PermissionMode.DEFAULT,
        ),
        ToolExecutionContext(run_config=config, permission_mode=PermissionMode.DEFAULT),
    )

    assert result.status == ToolStatus.ERROR
    assert "SECRET=1" not in result.content


@pytest.mark.asyncio
async def test_seatbelt_default_network_denied(tmp_path: Path) -> None:
    config = AgentRunConfig(shell_sandbox_backend="seatbelt", shell_network_policy="deny")
    policy = shell_policy_report(command="curl https://example.com", mode=PermissionMode.BYPASS, cwd=tmp_path, run_config=config)
    assert policy.network

    result = await ShellRunner().run(
        ShellRunRequest(
            command="python3 -c \"import socket; socket.create_connection(('example.com', 80), timeout=1)\"",
            cwd=tmp_path,
            workspace=tmp_path,
            timeout_seconds=5,
            policy=policy,
            permission_mode=PermissionMode.BYPASS,
        ),
        ToolExecutionContext(run_config=config, permission_mode=PermissionMode.BYPASS),
    )

    assert result.status == ToolStatus.ERROR
    assert result.metadata["shell_network"] is True

"""平台持有调用生命周期，Harness 持有会话资源。仅供可信的服务端代码调用。"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from agentlab.providers.base import LLMProvider
from agentlab.runtime import AgentLabRuntime
from agentlab.security.models import PermissionMode


@asynccontextmanager
async def open_runtime(workspace: Path, *, provider: LLMProvider | None = None) -> AsyncIterator[AgentLabRuntime]:
    """只接收调用方已批准的工作区。无人处理的审批沿用 Harness 的拒绝策略。"""
    root = workspace.resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    runtime = AgentLabRuntime(cwd=root, provider=provider, permission_mode=PermissionMode.DEFAULT)
    try:
        yield runtime
    finally:
        await runtime.close()

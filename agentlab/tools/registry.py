"""Tool lookup and schema helpers."""

from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError

from agentlab.permissions import PermissionMode, READ_TOOLS
from agentlab.tools.base import Tool, ToolResult, ToolStatus
from agentlab.tools.filesystem import (
    EditFileTool,
    ListDirTool,
    ReadFileTool,
    RunShellTool,
    SearchTextTool,
    WriteFileTool,
)


class ToolRegistry:
    def __init__(self, tools: list[Tool]) -> None:
        self._tools = {tool.name: tool for tool in tools}

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def schemas(self, mode: PermissionMode) -> list[dict]:
        tools = self._tools.values()
        if mode == PermissionMode.PLAN:
            tools = [tool for tool in tools if tool.name in READ_TOOLS]
        return [tool.schema() for tool in tools]

    async def run_validated(self, name: str, arguments: dict) -> ToolResult:
        tool = self.get(name)
        if tool is None:
            return ToolResult(ToolStatus.ERROR, f"Unknown tool: {name}")
        try:
            args = tool.args_model.model_validate(arguments)
        except ValidationError as exc:
            return ToolResult(ToolStatus.ERROR, f"Invalid arguments for {name}: {exc}")
        return await tool.run(args)


def create_default_registry(cwd: Path) -> ToolRegistry:
    return ToolRegistry(
        [
            ReadFileTool(cwd),
            ListDirTool(cwd),
            SearchTextTool(cwd),
            EditFileTool(cwd),
            WriteFileTool(cwd),
            RunShellTool(cwd),
        ]
    )


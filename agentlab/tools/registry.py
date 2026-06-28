"""Tool lookup and schema helpers."""

from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError

from agentlab.permissions import PermissionMode
from agentlab.tools.base import Tool, ToolExecutionContext, ToolResult, ToolStatus
from agentlab.tools.filesystem import (
    BatchReplaceTool,
    EditFileTool,
    DispatchParallelSubagentsTool,
    DispatchSubagentTool,
    GlobFilesTool,
    ListDirTool,
    ReadFileTool,
    ReadToolResultTool,
    RunShellTool,
    SearchTextTool,
    WriteFileTool,
)
from agentlab.tools.mcp import (
    McpCallToolTool,
    McpListServersTool,
    McpListToolsTool,
    call_mcp_direct_tool,
    mcp_direct_schema,
    mcp_tool_annotations,
)
from agentlab.tools.planning import AskUserQuestionTool, ProposePlanTool
from agentlab.tools.tasks import TaskCreateTool, TaskGetTool, TaskListTool, TaskNextTool, TaskReplanTool, TaskUpdateTool


class ToolRegistry:
    def __init__(self, tools: list[Tool], *, mcp_manager=None) -> None:
        self._tools = {tool.name: tool for tool in tools}
        self.mcp_manager = mcp_manager

    def get(self, name: str) -> Tool | None:
        if self._is_mcp_direct_name(name):
            return _McpDirectTool(name, self.mcp_manager)
        return self._tools.get(name)

    def schemas(self, mode: PermissionMode) -> list[dict]:
        tools = self._tools.values()
        if mode == PermissionMode.PLAN:
            tools = [tool for tool in tools if tool.tool_annotations.read_only or tool.name == "run_shell"]
        else:
            tools = [tool for tool in tools if not getattr(tool, "plan_only", False)]
        schemas = [tool.schema() for tool in tools]
        if self.mcp_manager is not None:
            for tool in self.mcp_manager.cached_tools():
                if mode != PermissionMode.PLAN or (tool.plan_safe and not tool.destructive):
                    schemas.append(mcp_direct_schema(tool))
        return schemas

    async def run_validated(self, name: str, arguments: dict, ctx: ToolExecutionContext | None = None) -> ToolResult:
        if self._is_mcp_direct_name(name):
            if self.mcp_manager is None:
                return ToolResult(ToolStatus.ERROR, "MCP manager is not configured.", {"error_type": "tool_error", "mcp": True})
            return await call_mcp_direct_tool(self.mcp_manager, name, arguments, ctx or ToolExecutionContext())
        tool = self.get(name)
        if tool is None:
            return ToolResult(ToolStatus.ERROR, f"Unknown tool: {name}", {"error_type": "tool_error"})
        try:
            args = tool.args_model.model_validate(arguments)
        except ValidationError as exc:
            return ToolResult(ToolStatus.ERROR, f"Invalid arguments for {name}: {exc}", {"error_type": "validation_error"})
        return await tool.run(args, ctx or ToolExecutionContext())

    def _is_mcp_direct_name(self, name: str) -> bool:
        return name.startswith("mcp__") and name not in self._tools


def create_default_registry(cwd: Path, *, mcp_manager=None) -> ToolRegistry:
    return ToolRegistry(
        [
            ReadFileTool(cwd),
            ReadToolResultTool(cwd),
            ListDirTool(cwd),
            SearchTextTool(cwd),
            GlobFilesTool(cwd),
            EditFileTool(cwd),
            BatchReplaceTool(cwd),
            WriteFileTool(cwd),
            RunShellTool(cwd),
            DispatchSubagentTool(cwd),
            DispatchParallelSubagentsTool(cwd),
            McpListServersTool(mcp_manager),
            McpListToolsTool(mcp_manager),
            McpCallToolTool(mcp_manager),
            AskUserQuestionTool(cwd),
            ProposePlanTool(cwd),
            TaskCreateTool(cwd),
            TaskUpdateTool(cwd),
            TaskReplanTool(cwd),
            TaskListTool(cwd),
            TaskNextTool(cwd),
            TaskGetTool(cwd),
        ],
        mcp_manager=mcp_manager,
    )


class _McpDirectTool(Tool):
    name: str
    description = "Direct MCP tool call."
    args_model = object  # type: ignore[assignment]

    def __init__(self, name: str, manager) -> None:
        self.name = name
        self.manager = manager

    def schema(self) -> dict:
        tool = self.manager.cached_tool_by_direct_name(self.name) if self.manager is not None else None
        if tool is None:
            return {
                "type": "function",
                "function": {
                    "name": self.name,
                    "description": "Unknown MCP tool.",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        return mcp_direct_schema(tool)

    @property
    def tool_annotations(self):
        tool = self.manager.cached_tool_by_direct_name(self.name) if self.manager is not None else None
        return mcp_tool_annotations(tool)

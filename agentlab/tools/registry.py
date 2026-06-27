"""Tool lookup and schema helpers."""

from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError

from agentlab.permissions import PermissionMode, READ_TOOLS
from agentlab.tools.base import Tool, ToolExecutionContext, ToolResult, ToolStatus
from agentlab.tools.filesystem import (
    BatchReplaceTool,
    EditFileTool,
    DispatchParallelSubagentsTool,
    DispatchSubagentTool,
    GlobFilesTool,
    ListDirTool,
    ReadFileTool,
    RunShellTool,
    SearchTextTool,
    WriteFileTool,
)
from agentlab.tools.planning import AskUserQuestionTool, ProposePlanTool
from agentlab.tools.tasks import TaskCreateTool, TaskGetTool, TaskListTool, TaskNextTool, TaskReplanTool, TaskUpdateTool


class ToolRegistry:
    def __init__(self, tools: list[Tool]) -> None:
        self._tools = {tool.name: tool for tool in tools}

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def schemas(self, mode: PermissionMode) -> list[dict]:
        tools = self._tools.values()
        if mode == PermissionMode.PLAN:
            tools = [tool for tool in tools if tool.tool_annotations.read_only or tool.name == "run_shell"]
        else:
            tools = [tool for tool in tools if not getattr(tool, "plan_only", False)]
        return [tool.schema() for tool in tools]

    async def run_validated(self, name: str, arguments: dict, ctx: ToolExecutionContext | None = None) -> ToolResult:
        tool = self.get(name)
        if tool is None:
            return ToolResult(ToolStatus.ERROR, f"Unknown tool: {name}", {"error_type": "tool_error"})
        try:
            args = tool.args_model.model_validate(arguments)
        except ValidationError as exc:
            return ToolResult(ToolStatus.ERROR, f"Invalid arguments for {name}: {exc}", {"error_type": "validation_error"})
        return await tool.run(args, ctx or ToolExecutionContext())


def create_default_registry(cwd: Path) -> ToolRegistry:
    return ToolRegistry(
        [
            ReadFileTool(cwd),
            ListDirTool(cwd),
            SearchTextTool(cwd),
            GlobFilesTool(cwd),
            EditFileTool(cwd),
            BatchReplaceTool(cwd),
            WriteFileTool(cwd),
            RunShellTool(cwd),
            DispatchSubagentTool(cwd),
            DispatchParallelSubagentsTool(cwd),
            AskUserQuestionTool(cwd),
            ProposePlanTool(cwd),
            TaskCreateTool(cwd),
            TaskUpdateTool(cwd),
            TaskReplanTool(cwd),
            TaskListTool(cwd),
            TaskNextTool(cwd),
            TaskGetTool(cwd),
        ]
    )

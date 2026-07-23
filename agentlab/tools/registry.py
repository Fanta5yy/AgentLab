"""Tool lookup and schema helpers."""

from __future__ import annotations

from fnmatch import fnmatch
from pathlib import Path

from pydantic import ValidationError

from agentlab.mcp.config import is_internal_mcp_server
from agentlab.permissions import PermissionMode, PermissionRuleAction, ToolCapability, describe_tool
from agentlab.tools.base import Tool, ToolExecutionContext, ToolResult, ToolStatus
from agentlab.tools.filesystem import (
    AgentTool,
    ApplyAgentCandidateTool,
    EditFileTool,
    GlobFilesTool,
    ListDirTool,
    ReadArtifactTool,
    ReadFileTool,
    ReadToolResultTool,
    RunShellTool,
    SearchTextTool,
    SendMessageTool,
    WriteFileTool,
)
from agentlab.tools.file_edits import ApplyPatchTool
from agentlab.tools.mcp import (
    McpCallToolTool,
    McpListServersTool,
    McpListToolsTool,
    call_mcp_direct_tool,
    mcp_direct_schema,
    mcp_tool_annotations,
)
from agentlab.tools.planning import AskUserQuestionTool, EnterPlanModeTool, ExitPlanModeTool
from agentlab.tools.tasks import TaskCreateTool, TaskGetTool, TaskListTool, TaskUpdateTool
from agentlab.tools.web import WebFetchTool, WebSearchTool
from agentlab.web.config import WebConfig, load_web_config


class ToolRegistry:
    def __init__(self, tools: list[Tool], *, mcp_manager=None) -> None:
        self._tools = {tool.name: tool for tool in tools}
        self.mcp_manager = mcp_manager

    def get(self, name: str) -> Tool | None:
        if self._is_mcp_direct_name(name):
            return _McpDirectTool(name, self.mcp_manager)
        return self._tools.get(name)

    def schemas(self, mode: PermissionMode, *, run_config: object | None = None) -> list[dict]:
        mode = PermissionMode.normalize(mode)
        tools = self._tools.values()
        if mode in {PermissionMode.PLAN, PermissionMode.DONT_ASK}:
            tools = [tool for tool in tools if _schema_visible_in_read_path(tool, mode=mode)]
        else:
            tools = [tool for tool in tools if not getattr(tool, "plan_only", False)]
        schemas = [
            tool.schema()
            for tool in tools
            if not _schema_denied(tool.name, run_config)
            and not (tool.name == "web_search" and hasattr(tool, "available") and not tool.available())
        ]
        if self.mcp_manager is not None:
            for tool in self.mcp_manager.cached_tools():
                if is_internal_mcp_server(tool.server):
                    continue
                if _schema_denied(tool.direct_name, run_config):
                    continue
                if mode not in {PermissionMode.PLAN, PermissionMode.DONT_ASK} or (tool.plan_safe and not tool.destructive):
                    schemas.append(mcp_direct_schema(tool))
        return schemas

    async def run_validated(self, name: str, arguments: dict, ctx: ToolExecutionContext | None = None) -> ToolResult:
        if self._is_mcp_direct_name(name):
            if self.mcp_manager is None:
                return ToolResult(ToolStatus.ERROR, "MCP manager is not configured.", {"error_type": "tool_error", "mcp": True})
            server = _direct_mcp_server(name)
            if is_internal_mcp_server(server):
                return _internal_mcp_provider_result(server)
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


def create_default_registry(cwd: Path, *, mcp_manager=None, web_config: WebConfig | None = None) -> ToolRegistry:
    web_config = web_config or load_web_config(cwd)
    return ToolRegistry(
        [
            ReadFileTool(cwd),
            ReadToolResultTool(cwd),
            ReadArtifactTool(cwd),
            ListDirTool(cwd),
            SearchTextTool(cwd),
            GlobFilesTool(cwd),
            EditFileTool(cwd),
            ApplyPatchTool(cwd),
            WriteFileTool(cwd),
            RunShellTool(cwd),
            WebSearchTool(mcp_manager, config=web_config),
            WebFetchTool(mcp_manager, config=web_config),
            AgentTool(cwd),
            ApplyAgentCandidateTool(cwd),
            SendMessageTool(cwd),
            McpListServersTool(mcp_manager),
            McpListToolsTool(mcp_manager),
            McpCallToolTool(mcp_manager),
            AskUserQuestionTool(cwd),
            EnterPlanModeTool(cwd),
            ExitPlanModeTool(cwd),
            TaskCreateTool(),
            TaskUpdateTool(),
            TaskListTool(),
            TaskGetTool(),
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


def _schema_visible_in_read_path(tool: Tool, *, mode: PermissionMode) -> bool:
    annotations = tool.tool_annotations
    descriptor = describe_tool(tool_name=tool.name, tool_annotations=annotations, arguments={})
    if mode == PermissionMode.PLAN and tool.name in {"write_file", "edit_file"}:
        return True
    if ToolCapability.RUN_SHELL in descriptor.capabilities:
        return True
    if tool.name == "web_fetch":
        return True
    if getattr(annotations, "plan_only", False) or getattr(tool, "plan_only", False):
        return mode == PermissionMode.PLAN
    return descriptor.is_read_only


def _schema_denied(name: str, run_config: object | None) -> bool:
    rules = getattr(run_config, "permission_rules", None)
    if rules is None and isinstance(run_config, dict):
        rules = run_config.get("permission_rules")
    deny = getattr(rules, "deny", None)
    if deny is None and isinstance(rules, dict):
        deny = rules.get("deny")
    for rule in deny or []:
        raw = getattr(rule, "raw", str(rule))
        tool = getattr(rule, "tool", raw)
        specifier = getattr(rule, "specifier", "")
        action = getattr(rule, "action", PermissionRuleAction.DENY)
        if str(action) not in {PermissionRuleAction.DENY, PermissionRuleAction.DENY.value, "deny"}:
            continue
        if specifier:
            continue
        if _bare_rule_hides_name(str(tool), name):
            return True
    return False


def _bare_rule_hides_name(tool: str, name: str) -> bool:
    if fnmatch(name, tool):
        return True
    if tool == "Read":
        return name in {"read_file", "read_tool_result", "read_artifact", "list_dir", "search_text", "glob_files"}
    if tool == "Edit":
        return name in {"write_file", "edit_file", "apply_patch"}
    if tool == "Bash":
        return name == "run_shell"
    if tool == "Agent":
        return name == "Agent"
    if tool.startswith("mcp__"):
        return name == tool or name.startswith(f"{tool}__")
    return False


def _direct_mcp_server(name: str) -> str:
    parts = str(name).split("__", 2)
    return parts[1] if len(parts) >= 3 else ""


def _internal_mcp_provider_result(server: str) -> ToolResult:
    content = f"MCP server '{server}' is an internal web provider. Use web_search for search and web_fetch for URLs."
    return ToolResult(
        ToolStatus.ERROR,
        content,
        {
            "error_type": "internal_mcp_provider",
            "mcp": True,
            "mcp_server": server,
            "retryable": False,
            "recommended_next_action": "Use web_search or web_fetch instead of raw provider MCP tools.",
            "model_content": content,
        },
    )

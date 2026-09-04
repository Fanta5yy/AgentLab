"""Tool lookup and schema helpers."""

from __future__ import annotations

from fnmatch import fnmatch
from pathlib import Path

from pydantic import ValidationError

from agentlab.mcp.config import is_internal_mcp_server
from agentlab.permissions import (
    PermissionMode,
    PermissionRuleAction,
    ToolCapability,
    describe_tool,
    tool_allowlist_allows,
    tool_allowlist_may_expose,
)
from agentlab.tools.base import Tool, ToolExecutionContext, ToolResult, ToolStatus
from agentlab.tools.filesystem import (
    AgentTool,
    ApplyAgentCandidateTool,
    BashTool,
    EditFileTool,
    GlobFilesTool,
    GlobTool,
    GrepTool,
    ListDirTool,
    ReadArtifactTool,
    ReadFileTool,
    ReadTool,
    ReadToolResultTool,
    ShellJobReadTool,
    ShellJobStopTool,
    SearchTextTool,
    SendMessageTool,
    TeamMessageTool,
    TaskStopTool,
    WriteFileTool,
    WriteTool,
    EditTool,
    NotebookEditTool,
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

    @staticmethod
    def agent_tool_allowed(name: str, run_config: object | None = None) -> bool:
        """Whether a profile-level tool allowlist exposes ``name``.

        Permission rules decide *whether* an exposed tool may run.  This
        narrower profile contract decides whether the model should see or be
        able to invoke the tool at all.  Keeping the check here lets both
        schema generation and the executor use identical alias/MCP semantics.
        """

        allowed = getattr(run_config, "agent_tool_allowlist", None)
        if allowed is None and isinstance(run_config, dict):
            allowed = run_config.get("agent_tool_allowlist")
        denied = getattr(run_config, "agent_tool_disallowlist", ())
        if isinstance(run_config, dict):
            denied = run_config.get("agent_tool_disallowlist", denied)
        if allowed is None:
            allowed_values = None
        else:
            allowed_values = {str(item) for item in allowed}
        denied_values = {str(item) for item in (denied or ())}
        aliases = {
            "Read": {"read_file"},
            "Glob": {"glob_files"},
            "Grep": {"search_text"},
            "Edit": {"edit_file"},
            "Write": {"write_file"},
        }
        if name in denied_values or any(name in aliases.get(item, set()) or item in aliases.get(name, set()) for item in denied_values):
            return False
        if allowed_values is None:
            return True
        if "*" in allowed_values or name in allowed_values:
            return True
        if name in aliases and aliases[name] & allowed_values:
            return True
        if name.startswith("mcp__"):
            return any(item == "mcp__" or (item.endswith("*") and fnmatch(name, item)) for item in allowed_values)
        return False

    def schemas(self, mode: PermissionMode, *, run_config: object | None = None) -> list[dict]:
        mode = PermissionMode.normalize(mode)
        tools = self._tools.values()
        if mode == PermissionMode.PLAN:
            tools = [tool for tool in tools if _schema_visible_in_read_path(tool, mode=mode)]
        else:
            tools = [tool for tool in tools if not getattr(tool, "plan_only", False)]
        legacy = {"read_file", "list_dir", "search_text", "glob_files", "edit_file", "write_file"}
        # apply_agent_candidate is invoked by the parent loop's sandbox-review
        # flow, never offered to the model; the generic mcp_* tools only help
        # when at least one MCP server is actually configured.
        internal = {"apply_agent_candidate"}
        generic_mcp = {"mcp_call_tool", "mcp_list_servers", "mcp_list_tools"}
        mcp_configured = _manager_has_mcp(self.mcp_manager)
        schemas = [
            tool.schema()
            for tool in tools
            if self.agent_tool_allowed(tool.name, run_config)
            if tool.name not in legacy
            if tool.name not in internal
            if not (tool.name == "TeamMessage" and not bool(getattr(run_config, "teams_enabled", False)))
            if not (tool.name in generic_mcp and not mcp_configured)
            if not _schema_denied(tool.name, run_config)
            and _schema_allowed_by_workflow(tool.name, tool.tool_annotations, run_config)
            and not (tool.name == "web_search" and hasattr(tool, "available") and not tool.available())
        ]
        if self.mcp_manager is not None:
            allowed_mcp_servers = getattr(run_config, "agent_mcp_servers", None)
            if allowed_mcp_servers is None and isinstance(run_config, dict):
                allowed_mcp_servers = run_config.get("agent_mcp_servers")
            allowed_mcp_servers = {str(item) for item in allowed_mcp_servers} if allowed_mcp_servers is not None else None
            for tool in self.mcp_manager.cached_tools():
                if is_internal_mcp_server(tool.server):
                    continue
                if allowed_mcp_servers is not None and str(tool.server) not in allowed_mcp_servers:
                    continue
                if not self.agent_tool_allowed(tool.direct_name, run_config):
                    continue
                if _schema_denied(tool.direct_name, run_config):
                    continue
                if not _schema_allowed_by_workflow(tool.direct_name, mcp_tool_annotations(tool), run_config):
                    continue
                if mode != PermissionMode.PLAN or (tool.plan_safe and not tool.destructive):
                    schemas.append(mcp_direct_schema(tool))
        return schemas

    async def run_validated(self, name: str, arguments: dict, ctx: ToolExecutionContext | None = None) -> ToolResult:
        context = ctx or ToolExecutionContext()
        # Enforce the active profile boundary at the final execution layer as
        # well as during planning/schema generation.  This prevents callers
        # that invoke the registry directly (including dynamic MCP names)
        # from bypassing the profile's tool allow/deny contract.
        if not self.agent_tool_allowed(name, context.run_config):
            return ToolResult(
                ToolStatus.DENIED,
                f"Tool {name} is outside the active agent profile's tool set.",
                {"error_type": "agent_tool_not_allowed", "agent_tool_not_allowed": True, "requested_tool": name},
            )
        allowed_mcp_servers = getattr(context.run_config, "agent_mcp_servers", None)
        if allowed_mcp_servers is None and isinstance(context.run_config, dict):
            allowed_mcp_servers = context.run_config.get("agent_mcp_servers")
        if allowed_mcp_servers is not None and name in {"mcp_call_tool", "mcp_list_tools"}:
            requested_server = str(arguments.get("server") or "")
            if requested_server and requested_server not in {str(item) for item in allowed_mcp_servers}:
                return ToolResult(
                    ToolStatus.DENIED,
                    f"MCP server {requested_server} is outside the active agent profile's server set.",
                    {"error_type": "agent_mcp_server_not_allowed", "agent_tool_not_allowed": True, "server": requested_server},
                )
        if self._is_mcp_direct_name(name):
            if self.mcp_manager is None:
                return ToolResult(ToolStatus.ERROR, "MCP manager is not configured.", {"error_type": "tool_error", "mcp": True})
            if allowed_mcp_servers is not None:
                server = _direct_mcp_server(name)
                if server not in {str(item) for item in allowed_mcp_servers}:
                    return ToolResult(
                        ToolStatus.DENIED,
                        f"MCP server {server} is outside the active agent profile's server set.",
                        {"error_type": "agent_mcp_server_not_allowed", "agent_tool_not_allowed": True, "server": server},
                    )
            direct = self.get(name)
            if direct is not None and not _workflow_allows(name, direct.tool_annotations, arguments, context):
                return ToolResult(ToolStatus.DENIED, f"Tool {name} is outside this workflow's allowed-tools policy.", {"error_type": "workflow_tool_denied"})
            server = _direct_mcp_server(name)
            if is_internal_mcp_server(server):
                return _internal_mcp_provider_result(server)
            return await call_mcp_direct_tool(self.mcp_manager, name, arguments, context)
        tool = self.get(name)
        if tool is None:
            return ToolResult(ToolStatus.ERROR, f"Unknown tool: {name}", {"error_type": "tool_error"})
        try:
            args = tool.args_model.model_validate(arguments)
        except ValidationError as exc:
            return ToolResult(ToolStatus.ERROR, f"Invalid arguments for {name}: {exc}", {"error_type": "validation_error"})
        validated = args.model_dump(by_alias=True) if hasattr(args, "model_dump") else arguments
        if not _workflow_allows(name, tool.tool_annotations, validated, context):
            return ToolResult(
                ToolStatus.DENIED,
                f"Tool {name} is outside this workflow's allowed-tools policy.",
                {"error_type": "workflow_tool_denied"},
            )
        return await tool.run(args, context)

    def _is_mcp_direct_name(self, name: str) -> bool:
        return name.startswith("mcp__") and name not in self._tools


def create_default_registry(cwd: Path, *, mcp_manager=None, web_config: WebConfig | None = None) -> ToolRegistry:
    web_config = web_config or load_web_config(cwd)
    return ToolRegistry(
        [
            ReadTool(cwd),
            GlobTool(cwd),
            GrepTool(cwd),
            EditTool(cwd),
            WriteTool(cwd),
            NotebookEditTool(cwd),
            # Keep historical implementations addressable for read-only
            # transcript replay and old tests; they are never provider-visible.
            ReadFileTool(cwd),
            ReadToolResultTool(cwd),
            ReadArtifactTool(cwd),
            ListDirTool(cwd),
            SearchTextTool(cwd),
            GlobFilesTool(cwd),
            EditFileTool(cwd),
            ApplyPatchTool(cwd),
            WriteFileTool(cwd),
            BashTool(cwd),
            ShellJobReadTool(cwd),
            ShellJobStopTool(cwd),
            WebSearchTool(mcp_manager, config=web_config),
            WebFetchTool(mcp_manager, config=web_config),
            AgentTool(cwd),
            ApplyAgentCandidateTool(cwd),
            SendMessageTool(cwd),
            TeamMessageTool(cwd),
            TaskStopTool(cwd),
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


def _manager_has_mcp(manager) -> bool:
    """Whether a real or duck-typed MCP manager reports configured servers.

    Real managers expose configured(); fakes used in tests expose cached_tools()
    or a tools list. Treat either as configured, so the generic mcp_* tools are
    only hidden when there is genuinely nothing to call.
    """
    if manager is None:
        return False
    configured = getattr(manager, "configured", None)
    if callable(configured):
        try:
            return bool(configured())
        except Exception:
            return False
    try:
        return bool(manager.cached_tools())
    except Exception:
        return bool(getattr(manager, "tools", None))


def _schema_visible_in_read_path(tool: Tool, *, mode: PermissionMode) -> bool:
    annotations = tool.tool_annotations
    descriptor = describe_tool(tool_name=tool.name, tool_annotations=annotations, arguments={})
    if mode == PermissionMode.PLAN and tool.name in {"Write", "Edit", "NotebookEdit", "write_file", "edit_file"}:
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


def _schema_allowed_by_workflow(name: str, annotations: object | None, run_config: object | None) -> bool:
    rules = tuple(getattr(run_config, "tool_allowlist", ()) or ())
    return tool_allowlist_may_expose(rules, tool_name=name, tool_annotations=annotations)


def _workflow_allows(name: str, annotations: object | None, arguments: dict, context: ToolExecutionContext) -> bool:
    rules = tuple(getattr(context.run_config, "tool_allowlist", ()) or ())
    return tool_allowlist_allows(
        rules,
        tool_name=name,
        tool_annotations=annotations,
        arguments=arguments,
        cwd=getattr(context.session, "cwd", None) or getattr(context, "cwd", None) or Path.cwd(),
    )


def _bare_rule_hides_name(tool: str, name: str) -> bool:
    if fnmatch(name, tool):
        return True
    if tool == "Read":
        return name in {"Read", "read_file", "read_tool_result", "read_artifact", "list_dir", "search_text", "glob_files", "Glob", "Grep"}
    if tool == "Edit":
        return name in {"Write", "Edit", "NotebookEdit", "write_file", "edit_file", "apply_patch"}
    if tool == "Bash":
        return name == "Bash"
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

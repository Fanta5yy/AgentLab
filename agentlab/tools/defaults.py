"""将内置工具和可选服务组装到一个注册表。"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from agentlab.tools.agents import AgentTool
from agentlab.tools.artifacts import ReadArtifactTool, ReadToolResultTool
from agentlab.tools.bash import BashTool, ShellJobReadTool, ShellJobStopTool
from agentlab.tools.candidates import ApplyAgentCandidateTool
from agentlab.tools.files.edit import EditFileTool, EditTool, NotebookEditTool, WriteFileTool, WriteTool
from agentlab.tools.files.patch import ApplyPatchTool
from agentlab.tools.files.read import ReadFileTool, ReadTool
from agentlab.tools.files.search import GlobFilesTool, GlobTool, GrepTool, ListDirTool, SearchTextTool
from agentlab.tools.mcp import McpCallToolTool, McpListServersTool, McpListToolsTool
from agentlab.tools.messages import SendMessageTool, TaskStopTool, TeamMessageTool
from agentlab.tools.planning import AskUserQuestionTool, EnterPlanModeTool, ExitPlanModeTool
from agentlab.tools.registry import ToolRegistry
from agentlab.tools.tasks import TaskCreateTool, TaskGetTool, TaskListTool, TaskUpdateTool
from agentlab.tools.web import WebFetchTool, WebSearchTool
from agentlab.web.deepseek import DeepSeekWebClient


def create_default_registry(cwd: Path, *, mcp_manager=None, env: Mapping[str, str] | None = None) -> ToolRegistry:
    web = DeepSeekWebClient(cwd, env=env)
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
            WebSearchTool(web),
            WebFetchTool(web),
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

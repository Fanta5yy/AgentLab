"""Read-only exploration subagent."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from agentlab.core.context import ContextManager
from agentlab.core.models import AgentRunConfig
from agentlab.permissions import PermissionMode
from agentlab.providers.base import LLMProvider, ToolCall
from agentlab.session import SessionStore
from agentlab.tools import ToolStatus
from agentlab.tools.base import ToolExecutionContext
from agentlab.tools.filesystem import GlobFilesTool, ListDirTool, ReadFileTool, SearchTextTool
from agentlab.tools.registry import ToolRegistry
from agentlab.tools.tasks import TaskListTool, TaskUpdateTool

EXPLORE_PROMPT = """You are AgentLab Explore, a read-only codebase research subagent.
Investigate the delegated task in your own context window. Use only read-only tools.
Return a concise summary with key findings, relevant files, and open risks. Do not modify files or run shell commands."""


@dataclass(slots=True)
class ExploreResult:
    summary: str
    model_calls: int
    tool_steps: int
    files_read: list[str] = field(default_factory=list)


class ExploreSubagent:
    def __init__(
        self,
        cwd: Path,
        *,
        provider: LLMProvider | None = None,
        model: str = "",
        parent_session: SessionStore | None = None,
        run_config: AgentRunConfig | None = None,
        max_turns: int = 3,
        max_tool_steps: int = 8,
        owner: str | None = None,
    ) -> None:
        self.cwd = cwd.resolve()
        self.provider = provider
        self.model = model
        self.run_config = run_config or AgentRunConfig(max_model_calls=max_turns, max_tool_steps=max_tool_steps)
        self.max_turns = max_turns
        self.max_tool_steps = max_tool_steps
        self.owner = owner or f"explore:{uuid4().hex[:8]}"
        self.session = SessionStore(self.cwd, None)
        self.parent_session = parent_session
        self.context = ContextManager(self.cwd, self.session, EXPLORE_PROMPT, run_config=self.run_config)
        self.registry = ToolRegistry(
            [
                ReadFileTool(self.cwd),
                ListDirTool(self.cwd),
                SearchTextTool(self.cwd),
                GlobFilesTool(self.cwd),
                TaskUpdateTool(self.cwd),
                TaskListTool(self.cwd),
            ]
        )

    async def run(self, task: str, focus: str = "") -> ExploreResult:
        self.session.append_message({"role": "user", "content": self._task_prompt(task, focus)})
        if self.provider is None or not self.model:
            return self._fallback_result(task, focus)
        return await self._run_model_loop()

    async def _run_model_loop(self) -> ExploreResult:
        model_calls = 0
        tool_steps = 0
        files_read: list[str] = []
        final_text = ""
        while model_calls < self.max_turns:
            model_calls += 1
            messages = self.context.build_messages()
            response = await self.provider.complete(
                messages=messages,
                tools=self.registry.schemas(PermissionMode.PLAN),
                model=self.model,
            )
            assistant_message = {"role": "assistant", "content": response.content}
            if response.tool_calls:
                assistant_message["tool_calls"] = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
                    }
                    for call in response.tool_calls
                ]
            self.session.append_message(assistant_message)
            if not response.tool_calls:
                final_text = response.content
                break
            for tool_call in response.tool_calls:
                if tool_steps >= self.max_tool_steps:
                    final_text = f"Explore stopped after reaching max tool steps ({self.max_tool_steps})."
                    break
                result = await self._run_read_only_tool(tool_call)
                tool_steps += 1
                files_read.extend(path for path in result.files_read if path not in files_read)
                self.session.append_message(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": tool_call.name,
                        "content": result.to_model_content(),
                        "metadata": result.metadata,
                    }
                )
            if final_text:
                break
        if not final_text:
            final_text = f"Explore stopped after reaching max turns ({self.max_turns})."
        self.session.append_context_summary(
            {"source": "explore", "summary": final_text, "files_read": files_read, "model_calls": model_calls, "tool_steps": tool_steps}
        )
        return ExploreResult(summary=final_text, model_calls=model_calls, tool_steps=tool_steps, files_read=files_read)

    async def _run_read_only_tool(self, tool_call: ToolCall):
        tool = self.registry.get(tool_call.name)
        if tool is None or not tool.tool_annotations.read_only:
            from agentlab.tools import ToolResult

            return ToolResult(ToolStatus.DENIED, f"Explore subagent cannot use tool: {tool_call.name}", {"error_type": "permission_denied"})
        return await self.registry.run_validated(
            tool_call.name,
            tool_call.arguments,
            ToolExecutionContext(
                run_id=self.owner,
                session_id=self.session.session_id,
                session=self.parent_session or self.session,
                output_limit=self.run_config.tool_output_limit,
            ),
        )

    def _fallback_result(self, task: str, focus: str) -> ExploreResult:
        files_read = self._discover_files()[: self.max_tool_steps]
        summary = self._summarize(task, focus, files_read)
        self.session.append_context_summary(
            {
                "source": "explore",
                "task": task,
                "focus": focus,
                "files_read": files_read,
                "summary": summary,
            }
        )
        return ExploreResult(summary=summary, model_calls=1, tool_steps=len(files_read), files_read=files_read)

    def _discover_files(self) -> list[str]:
        files: list[str] = []
        for path in sorted(self.cwd.rglob("*")):
            if path.is_file() and ".agentlab" not in path.parts:
                files.append(str(path.relative_to(self.cwd)))
        return files

    def _task_prompt(self, task: str, focus: str) -> str:
        lines = [f"Explore task: {task}"]
        if focus:
            lines.append(f"Focus: {focus}")
        lines.append("Return only findings that help the parent agent continue.")
        return "\n".join(lines)

    def _summarize(self, task: str, focus: str, files_read: list[str]) -> str:
        lines = [f"explore task: {task}"]
        if focus:
            lines.append(f"focus: {focus}")
        if files_read:
            lines.append("files:")
            lines.extend(f"- {path}" for path in files_read[:12])
        return "\n".join(lines)

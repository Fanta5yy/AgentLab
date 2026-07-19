"""Direct shell shortcut execution outside the model loop."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from agentlab.core.agent import CodingAgent
from agentlab.core.models import ApprovalAction, ApprovalDecision, RunState, RunStatus
from agentlab.core.sandbox import GitWorktreeSandbox
from agentlab.core.tool_executor import PlannedToolCall
from agentlab.permissions import PermissionDecision
from agentlab.providers import ToolCall
from agentlab.tools import ToolResult, ToolStatus


@dataclass(frozen=True, slots=True)
class DirectShellResult:
    run_id: str
    command: str
    status: ToolStatus
    output: str
    final_text: str = ""


class DirectShellService:
    """Run one user-authored shell command through normal AgentLab policy."""

    def __init__(self, *, cwd: Path, agent: CodingAgent) -> None:
        self.cwd = cwd.resolve()
        self.agent = agent

    async def run(self, command: str) -> DirectShellResult:
        command = command.strip()
        if not command:
            raise ValueError("Shell command cannot be empty.")

        run_id = f"shell-{uuid4().hex}"
        run_state = RunState(run_id=run_id, user_text=f"!{command}", status=RunStatus.STARTED)
        sandbox = GitWorktreeSandbox(
            cwd=self.cwd,
            session=self.agent.session,
            run_id=run_id,
            worktree_base=self.agent.run_config.sandbox_worktree_base,
        )
        previous_sandbox = self.agent.executor.sandbox
        previous_active = self.agent._active_sandbox
        self.agent.executor.sandbox = sandbox
        self.agent._active_sandbox = sandbox
        tool_call = ToolCall(
            f"shell-call-{uuid4().hex[:12]}",
            "run_shell",
            {
                "command": command,
                "purpose": "User requested shell shortcut",
                "expected_effect": "Run the command exactly as typed by the user",
            },
        )
        await self.agent._emit_event(
            "run_started",
            run_state,
            {"user_text": f"!{command}", "model": "direct-shell", "source": "shell"},
        )
        self.agent.session.append_message({"role": "user", "content": f"!{command}", "metadata": {"source": "shell"}})

        result = ToolResult(ToolStatus.ERROR, "Shell command did not run.")
        final_text = ""
        started = False
        try:
            step, decision, outcome = self.agent.executor.plan(run_id, tool_call)
            payload = {
                "tool_call_id": tool_call.id,
                "name": tool_call.name,
                "arguments": tool_call.arguments,
                "decision": decision.value,
                "metadata": step.metadata,
                "model_call": 0,
                "tool_index": 0,
                "source": "shell",
            }
            await self.agent._emit_event("tool_requested", run_state, payload)
            if decision == PermissionDecision.ASK:
                await self.agent._emit_event("permission_requested", run_state, payload)
                approval = await self.agent.approve(tool_call, decision)
                if isinstance(approval, bool):
                    approval = ApprovalDecision.approve() if approval else ApprovalDecision.deny()
                self.agent.executor.remember_approval(tool_call, approval)
                if approval.action == ApprovalAction.GUIDANCE:
                    result = ToolResult(
                        ToolStatus.DENIED,
                        f"User provided guidance instead of approving run_shell: {approval.feedback}",
                        {
                            "error_type": "needs_user_guidance",
                            "status": "needs_user_guidance",
                            "feedback": approval.feedback,
                            "original_command": command,
                            **outcome.metadata_dict(),
                        },
                    )
                    step.status = ToolStatus.DENIED.value
                elif not approval.approved:
                    result = ToolResult(
                        ToolStatus.DENIED,
                        "User denied tool: run_shell",
                        {"error_type": "user_denied", **outcome.metadata_dict()},
                    )
                    step.status = ToolStatus.DENIED.value
                else:
                    decision = PermissionDecision.ALLOW
                    step.permission_decision = decision.value
                    await self.agent._emit_event("tool_started", run_state, payload)
                    started = True
                    result = await self._execute(step, tool_call, decision, outcome)
            elif decision == PermissionDecision.DENY:
                result = ToolResult(
                    ToolStatus.DENIED,
                    f"Permission denied for tool: run_shell\n\n{outcome.agent_instruction}",
                    {"error_type": outcome.action.value, **outcome.metadata_dict()},
                )
                step.status = ToolStatus.DENIED.value
            else:
                await self.agent._emit_event("tool_started", run_state, payload)
                started = True
                result = await self._execute(step, tool_call, decision, outcome)

            if not started and result.status not in {ToolStatus.DENIED, ToolStatus.CANCELLED}:
                await self.agent._emit_event("tool_started", run_state, payload)
            await self.agent._emit_event(
                "tool_finished",
                run_state,
                {
                    **payload,
                    "result": result.content,
                    "status": result.status.value,
                    "metadata": result.metadata,
                    "duration_ms": step.duration_ms,
                    "checkpoint_id": step.checkpoint_id,
                    "error_type": step.error_type,
                },
            )
            self.agent.session.append_message(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "name": tool_call.name,
                    "content": result.to_model_content(),
                    "metadata": result.metadata,
                }
            )
            final_text = await self.agent._finalize_sandbox(run_state, "")
            await self.agent._emit_event(
                "run_finished",
                run_state,
                {
                    "status": "ok" if result.status == ToolStatus.OK else result.status.value,
                    "final_text": final_text,
                    "model_calls": 0,
                    "verifications": 0,
                    "tool_steps": 1,
                    "source": "shell",
                },
            )
            return DirectShellResult(run_id, command, result.status, result.content, final_text)
        finally:
            if sandbox.active:
                await sandbox.discard()
            self.agent.executor.sandbox = previous_sandbox
            self.agent._active_sandbox = previous_active

    async def _execute(self, step, tool_call, decision, outcome) -> ToolResult:
        executed = await self.agent.executor.execute_many(
            [PlannedToolCall(step=step, tool_call=tool_call, decision=decision, outcome=outcome)]
        )
        return executed[0][1]

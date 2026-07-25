"""Direct shell shortcut execution outside the model loop."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from agentlab.core.agent import CodingAgent
from agentlab.core.models import ApprovalAction, ApprovalDecision, RunState, RunStatus
from agentlab.core.tool_executor import PlannedToolCall
from agentlab.permissions import PermissionDecision
from agentlab.permissions import shell_policy_report
from agentlab.providers import ToolCall
from agentlab.shell_runner import ShellExecutionOrigin, ShellRunRequest, ShellRunner
from agentlab.tools import ToolResult, ToolStatus
from agentlab.tools.base import ToolExecutionContext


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
        if not command.strip():
            raise ValueError("Shell command cannot be empty.")

        run_id = f"shell-{uuid4().hex}"
        run_state = RunState(run_id=run_id, user_text=f"!{command}", status=RunStatus.STARTED)
        policy = shell_policy_report(
            command=command,
            mode=self.agent.permission_mode,
            cwd=self.cwd,
            run_config=self.agent.run_config,
        )
        tool_call = ToolCall(
            f"shell-call-{uuid4().hex[:12]}",
            "run_shell",
            {
                "command": command,
                "purpose": "User requested shell shortcut",
                "expected_effect": "Run the command exactly as typed by the user",
                "write_paths": ["."] if policy.workspace_write else [],
                "direct_shell": True,
            },
        )
        await self.agent._emit_event(
            "run_started",
            run_state,
            {"user_text": f"!{command}", "model": "direct-shell", "source": "shell"},
        )
        user_message = self.agent.session.append_message({"role": "user", "content": f"!{command}", "metadata": {"source": "shell"}})
        self.agent.session.create_checkpoint(user_message, permission_mode=self.agent.permission_mode.value)

        # Direct shell is deliberately not an escape hatch for model tools.
        # When Seatbelt is unavailable only the exact text typed after `!` can
        # be run, following a one-shot confirmation that is never remembered.
        if not policy.sandbox_available:
            return await self._run_unsafe_direct_shell(run_id, run_state, command, policy)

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
            pass

    async def _execute(self, step, tool_call, decision, outcome) -> ToolResult:
        executed = await self.agent.executor.execute_many(
            [PlannedToolCall(step=step, tool_call=tool_call, decision=decision, outcome=outcome)]
        )
        return executed[0][1]

    async def _run_unsafe_direct_shell(self, run_id: str, run_state: RunState, command: str, policy) -> DirectShellResult:
        escalation = ToolCall(
            f"direct-shell-escalation-{uuid4().hex[:12]}",
            "DIRECT_SHELL_ESCALATION",
            {
                "command": command,
                "purpose": "Run the exact user-authored !command without Seatbelt",
                "expected_effect": "Execute exactly the command shown after the ! prefix",
                "unsafe_direct_shell": True,
                "remember_allowed": False,
            },
        )
        payload = {
            "tool_call_id": escalation.id,
            "name": escalation.name,
            "arguments": escalation.arguments,
            "decision": PermissionDecision.ASK.value,
            "model_call": 0,
            "tool_index": 0,
            "source": "shell",
            "unsafe_direct_shell": True,
            "shell_sandbox_status": "unavailable",
        }
        await self.agent._emit_event("tool_requested", run_state, payload)
        await self.agent._emit_event("permission_requested", run_state, payload)
        approval = await self.agent.approve(escalation, PermissionDecision.ASK)
        if isinstance(approval, bool):
            approval = ApprovalDecision.approve() if approval else ApprovalDecision.deny()
        if not approval.approved:
            result = ToolResult(
                ToolStatus.DENIED,
                "User denied unsafe direct shell escalation.",
                {"error_type": "unsafe_direct_shell_denied", "unsafe_direct_shell": True, **policy.metadata()},
            )
        else:
            await self.agent._emit_event("tool_started", run_state, payload)
            context = ToolExecutionContext(
                cwd=self.cwd,
                run_id=run_id,
                tool_call_id=escalation.id,
                session_id=self.agent.session.session_id,
                session=self.agent.session,
                run_config=self.agent.run_config,
                permission_mode=self.agent.permission_mode,
                output_limit=self.agent.run_config.tool_output_limit,
                emit_progress=lambda event: self.agent._emit_event("tool_progress", run_state, {**payload, **event}),
                is_cancelled=self.agent.is_cancelled,
                shell_execution_origin=ShellExecutionOrigin.USER_DIRECT.value,
            )
            result = await ShellRunner().run(
                ShellRunRequest(
                    command=command,
                    cwd=self.cwd,
                    workspace=self.cwd,
                    timeout_seconds=120,
                    policy=policy,
                    permission_mode=self.agent.permission_mode,
                    origin=ShellExecutionOrigin.USER_DIRECT,
                    unsafe_direct_confirmation=True,
                ),
                context,
            )
            result.metadata.update(
                {
                    "unsafe_direct_shell": True,
                    "exact_user_command": command,
                    "remember_allowed": False,
                    "confirmation": "direct_shell_escalation",
                }
            )
        await self.agent._emit_event(
            "tool_finished",
            run_state,
            {**payload, "result": result.content, "status": result.status.value, "metadata": result.metadata},
        )
        self.agent.session.append_message(
            {
                "role": "tool",
                "tool_call_id": escalation.id,
                "name": escalation.name,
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
                "unsafe_direct_shell": True,
            },
        )
        return DirectShellResult(run_id, command, result.status, result.content, final_text)

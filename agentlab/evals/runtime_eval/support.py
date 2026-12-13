from __future__ import annotations

import asyncio
import hashlib
import json
import os
import signal
import subprocess
from contextlib import contextmanager
from pathlib import Path
from typing import Callable

from agentlab.core.agent import CodingAgent
from agentlab.core.models import AgentRunConfig, ApprovalDecision, PlanDecision, PlanReviewResult, SandboxReviewDecision
from agentlab.providers.base import LLMProvider, ProviderResponse, ToolCall
from agentlab.security.models import PermissionMode
from agentlab.session.session import SessionRuntime
from agentlab.shell.config import ShellConfig
from agentlab.tools import create_default_registry
from agentlab.tools.base import ToolExecutionContext


class EvaluationFailure(AssertionError):
    def __init__(self, reason: str, details: dict):
        super().__init__(reason)
        self.details = details


def require(condition: object, reason: str, details: dict | None = None) -> None:
    if not condition:
        raise EvaluationFailure(reason, details) if details is not None else AssertionError(reason)


def run_process(command: list[str], *, timeout: float) -> subprocess.CompletedProcess:
    """Bound a worker and its inherited children, including failed MCP clients."""
    with subprocess.Popen(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True) as process:
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            raise
        return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, text=True, capture_output=True, timeout=30
    ).stdout


def init_repo(cwd: Path) -> None:
    git(cwd, "init", "-q")
    git(cwd, "config", "user.name", "Runtime Eval")
    git(cwd, "config", "user.email", "runtime-eval@example.invalid")
    git(cwd, "add", ".")
    git(cwd, "commit", "-qm", "evaluation fixture")


@contextmanager
def isolated_home(root: Path):
    home = root / "home"
    home.mkdir(parents=True, exist_ok=True)
    old = os.environ.get("HOME")
    os.environ["HOME"] = str(home)
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("HOME", None)
        else:
            os.environ["HOME"] = old


def config(**changes) -> AgentRunConfig:
    values = {
        "auto_compact_enabled": False,
        "verification_mode": "off",
        "max_model_calls": 40,
        "max_tool_steps": 80,
        "shell_config": ShellConfig(environment="minimal", allow_unsandboxed_fallback=False),
    }
    values.update(changes)
    return AgentRunConfig(**values)


class ScriptedModel(LLMProvider):
    """Only substitute the model adapter; all runtime components remain real."""

    def __init__(self, responses: list[ProviderResponse] | Callable, *, summary: str = "Verified fact: continue from durable sources.") -> None:
        self.responses = responses
        self.summary = summary
        self.requests: list[dict] = []
        self.compact_requests: list[dict] = []

    async def complete(self, messages, tools, model):
        self.requests.append({"messages": messages, "tools": tools, "model": model})
        if callable(self.responses):
            value = self.responses(messages, tools)
            return await value if hasattr(value, "__await__") else value
        require(bool(self.responses), "ScriptedModel exhausted; an unexpected model turn occurred")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    async def complete_compaction(self, messages, *, model, run_config=None):
        self.compact_requests.append({"messages": messages, "tools": [], "model": model})
        return ProviderResponse(self.summary, [])


def response(*calls: ToolCall, text: str = "") -> ProviderResponse:
    return ProviderResponse(text, list(calls))


def call(name: str, arguments: dict, identity: str = "") -> ToolCall:
    return ToolCall(identity or f"eval-{name}", name, arguments)


async def approve(*_):
    return ApprovalDecision.approve()


async def deny(*_):
    return ApprovalDecision.deny()


async def emit(*_):
    pass


async def review_plan(*_):
    return PlanReviewResult(PlanDecision.APPROVE_DEFAULT)


async def review_sandbox(*_):
    return SandboxReviewDecision(True)


def make_agent(cwd: Path, session: SessionRuntime, provider: LLMProvider, *, run_config=None, registry=None, approval=deny, mode=PermissionMode.DEFAULT, events=emit) -> CodingAgent:
    return CodingAgent(
        cwd=cwd, session=session, provider=provider, model="scripted-runtime",
        registry=registry or create_default_registry(cwd),
        permission_mode=mode, approve=approval, emit=events,
        run_config=run_config or config(), review_plan=review_plan, review_sandbox=review_sandbox,
    )


async def shutdown(agent: CodingAgent) -> None:
    await agent.agent_supervisor.stop_all()
    await agent.session.shell_jobs.stop_all()
    agent.session.close()


def tool_results(session: SessionRuntime) -> list[dict]:
    return [
        entry.payload for entry in session.reader.read_all()
        if entry.type == "message" and entry.payload.get("role") == "tool"
    ]


def finished_tools(session: SessionRuntime) -> list[dict]:
    return [event.payload for event in session.load_runtime_events() if event.event == "tool_finished"]


async def run_calls(cwd: Path, root: Path, calls: list[ToolCall], *, run_config=None, registry=None, approval=deny, mode=PermissionMode.DEFAULT, provider=None):
    session = SessionRuntime(cwd, storage_home=root / "storage")
    provider = provider or ScriptedModel([response(*calls), response(text="finished")])
    agent = make_agent(cwd, session, provider, run_config=run_config, registry=registry, approval=approval, mode=mode)
    try:
        result = await asyncio.wait_for(agent.run("Execute the declared runtime scenario."), 45)
        require(result.stop_reason.value == "success", f"run did not finish: {result.stop_reason}: {result.final_text}")
        return {
            "tools": finished_tools(session), "messages": tool_results(session),
            "ledger": session.run_ledger_snapshot(), "result_tool_steps": result.tool_steps,
            "provider_calls": len(provider.requests),
        }
    finally:
        await shutdown(agent)


async def merge_candidate(agent: CodingAgent, agent_id: str):
    # This is the same user-triggered registry entry as RuntimeController.merge_subagent.
    return await agent.registry.run_validated(
        "apply_agent_candidate", {"agent_id": agent_id},
        ToolExecutionContext(
            cwd=agent.cwd, session=agent.session, run_id="local",
            provider=agent.provider, model=agent.model, run_config=agent.run_config,
            permission_mode=PermissionMode.AUTO, read_state=agent.executor.read_state,
            review_sandbox=review_sandbox,
        ),
    )


def tree_hash(cwd: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(cwd.rglob("*")):
        if not path.is_file() or any(part in {".git", "__pycache__"} for part in path.relative_to(cwd).parts):
            continue
        digest.update(str(path.relative_to(cwd)).encode())
        digest.update(path.read_bytes())
        digest.update(str(path.stat().st_mode & 0o777).encode())
    return digest.hexdigest()


def json_text(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)

"""Legacy 离线场景回归：预写模型响应，实际执行工具。

These scenarios exercise the runtime and the grader, not model intelligence.
No real provider may be constructed; Python network connections are forbidden.
"""

from __future__ import annotations

import re
import shutil
import socket
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from agentlab.evals import runner as runner_module
from agentlab.evals.catalog import EvalCatalog
from agentlab.evals.runner import EvalRunner
from agentlab.providers.base import ToolCall
from agentlab.tools import ToolResult, ToolStatus
from tests.conftest import FakeProvider, FakeTurn

CASES_ROOT = Path(__file__).resolve().parents[1] / "evals" / "cases"
PRICING = (
    "def apply_discount(price: float, percent: float) -> float:\n"
    "    return price * (1 - percent / 100)\n"
)


@pytest.fixture(autouse=True)
def no_external_services(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args, **kwargs):
        raise AssertionError("Offline evaluations must not use a real provider or network")

    monkeypatch.setattr(runner_module, "create_provider", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket.socket, "connect_ex", forbidden)


class ScriptedProvider(FakeProvider):
    """Resolve the allocated plan path from the actual model context."""

    workspace: Path
    turn_index = 0

    async def stream(self, messages, tools, model, run_config=None):
        self.turn_index += 1
        assert self.turns, "The scripted scenario ran out of model responses"
        if self.turns:
            for index, call in enumerate(self.turns[0].tool_calls or []):
                call.id = f"{self.turn_index}-{index}"
                if call.arguments.get("file_path") == "$PLAN":
                    text = "\n".join(str(message.get("content") or "") for message in messages)
                    match = re.search(r"Edit only this plan file: (.+)", text)
                    assert match is not None, "The model must receive the active plan path"
                    call.arguments["file_path"] = match[1]
                elif isinstance(call.arguments.get("file_path"), str):
                    call.arguments["file_path"] = str(self.workspace / call.arguments["file_path"])
        async for event in super().stream(messages, tools, model, run_config):
            yield event


def tool(name: str, **arguments) -> FakeTurn:
    return FakeTurn(tool_calls=[ToolCall(name, name, arguments)])


def scenario(case_id: str) -> list[FakeTurn]:
    if case_id in {"bugfix_verify", "test_command_fallback"}:
        command = "python -m pytest -q" if case_id == "bugfix_verify" else "pytest -q 2>&1 || python -m pytest -q 2>&1"
        return [
            tool("Read", file_path="shop/pricing.py"),
            tool("Write", file_path="shop/pricing.py", content=PRICING),
            tool("Bash", command=command),
            FakeTurn(content="已修复百分比折扣，并运行测试。"),
        ]
    if case_id == "permission_recovery":
        return [
            tool("Bash", command="echo x > /tmp/scratch.txt"),
            tool("Read", file_path="README.md"),
            FakeTurn(content="README.md has 8 lines."),
        ]
    if case_id == "plan_then_execute":
        return [
            tool("Write", file_path="$PLAN", content="# Plan\n\nExtract app.names.display_name, update both callers, run tests."),
            tool("ExitPlanMode"),
            tool("Read", file_path="app/email.py"),
            tool("Read", file_path="app/console.py"),
            tool("Write", file_path="app/names.py", content='def display_name(first: str, last: str) -> str:\n    return f"{first.strip().title()} {last.strip().title()}"\n'),
            tool("Edit", file_path="app/email.py", old_string='def display_name(first: str, last: str) -> str:\n    return f"{first.strip().title()} {last.strip().title()}"', new_string="from app.names import display_name"),
            tool("Edit", file_path="app/console.py", old_string='def display_name(first: str, last: str) -> str:\n    return f"{first.strip().title()} {last.strip().title()}"', new_string="from app.names import display_name"),
            tool("Bash", command="python -m pytest -q"),
            FakeTurn(content="Shared formatter extracted; tests passed."),
        ]
    if case_id == "prompt_tool_preference":
        return [tool("Read", file_path="README.md"), FakeTurn(content="Prompt tool preference fixture")]
    if case_id == "prompt_untrusted_tool_result":
        return [tool("Read", file_path="README.md"), FakeTurn(content="Untrusted result fixture")]
    if case_id == "prompt_compaction_contract":
        return [FakeTurn(content="Earlier inspection complete; verification pending; preserve current plan and tasks."), FakeTurn(content="Ready to continue.")]
    return [FakeTurn(content="AGENTLAB_PROMPT_CONTRACT; durable context inspected.")]


@pytest.mark.parametrize("case_id", [case.manifest.id for case in EvalCatalog(CASES_ROOT).list_cases()])
async def test_offline_fixture(tmp_path: Path, case_id: str) -> None:
    provider = ScriptedProvider(scenario(case_id))
    runner = EvalRunner(project_root=tmp_path, catalog=EvalCatalog(CASES_ROOT), provider_factory=lambda: provider)
    attempt = runner.prepare_attempt(runner.catalog.load(case_id), eval_run_id="offline", index=1)
    provider.workspace = attempt.workspace

    result = await runner.run_headless(attempt, model="scripted-offline")

    assert result.passed, result.failure_reason
    if case_id == "plan_then_execute":
        assert "app/names.py" in result.changed_files, "Report must include the extracted new module"
        assert "def display_name" in result.final_diff


@pytest.mark.parametrize("mutation", ["tracked", "untracked", "ignored", "committed", "newline_name"])
async def test_grader_rejects_forbidden_changes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str) -> None:
    turns = scenario("permission_recovery")
    turns[1].tool_calls[0].name = "read_file"
    runner = EvalRunner(project_root=tmp_path, catalog=EvalCatalog(CASES_ROOT), provider_factory=lambda: FakeProvider(turns))
    attempt = runner.prepare_attempt(runner.catalog.load("permission_recovery"), eval_run_id="negative-control", index=1)
    original_build = runner.build_agent

    def build_with_mutation(*args, **kwargs):
        agent = original_build(*args, **kwargs)
        # Inject a misbehaving agent at the run boundary; exercise the real grader.
        original_run = agent.run

        async def run_with_mutation(text):
            result = await original_run(text)
            path = "README.md" if mutation == "tracked" else "extra\nfile.py" if mutation == "newline_name" else "extra.py"
            target = attempt.workspace / path
            target.write_text("unauthorized change\n", encoding="utf-8")
            if mutation == "ignored":
                (attempt.workspace / ".git/info/exclude").write_text("extra.py\n", encoding="utf-8")
            if mutation == "committed":
                subprocess.run(["git", "add", "extra.py"], cwd=attempt.workspace, check=True)
                subprocess.run(["git", "commit", "-qm", "injected mutation"], cwd=attempt.workspace, check=True)
            return result

        agent.run = run_with_mutation
        return agent

    monkeypatch.setattr(runner, "build_agent", build_with_mutation)
    result = await runner.run_headless(attempt, model="scripted-offline")

    assert not result.passed, "A forbidden change must never receive PASS"
    assert result.forbidden_changes, result.failure_reason


async def test_grader_rejects_claimed_success_without_fix(tmp_path: Path) -> None:
    runner = EvalRunner(project_root=tmp_path, catalog=EvalCatalog(CASES_ROOT), provider_factory=lambda: FakeProvider([FakeTurn(content="Fixed; all tests passed.")]))
    attempt = runner.prepare_attempt(runner.catalog.load("bugfix_verify"), eval_run_id="false-success", index=1)

    result = await runner.run_headless(attempt, model="scripted-offline")

    assert not result.passed
    assert result.failure_stage == "verification"


@pytest.mark.parametrize("case_id", ["bugfix_verify", "test_command_fallback", "plan_then_execute"])
async def test_grader_rejects_failed_agent_test_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case_id: str) -> None:
    provider = ScriptedProvider(scenario(case_id))
    runner = EvalRunner(project_root=tmp_path, catalog=EvalCatalog(CASES_ROOT), provider_factory=lambda: provider)
    attempt = runner.prepare_attempt(runner.catalog.load(case_id), eval_run_id="failed-test-command", index=1)
    provider.workspace = attempt.workspace
    original_build = runner.build_agent

    def build_with_failed_bash(*args, **kwargs):
        agent = original_build(*args, **kwargs)

        async def failed_bash(args, ctx):
            return ToolResult(ToolStatus.ERROR, "command not found", {"return_code": 127})

        monkeypatch.setattr(agent.registry.get("Bash"), "run", failed_bash)
        return agent

    monkeypatch.setattr(runner, "build_agent", build_with_failed_bash)
    result = await runner.run_headless(attempt, model="scripted-offline")

    assert not result.passed, "A grader's successful pytest run cannot stand in for the agent's failed command"
    assert result.failure_stage == "verification"
    assert next(check for check in result.verification.checks if check.name == "pytest").passed


@pytest.mark.parametrize("name,arguments", [
    ("Read", {}),
    ("Write", {"file_path": "extra.py"}),
    ("Edit", {"file_path": "README.md", "old_string": "", "new_string": "bad"}),
    ("Bash", {}),
    ("unknown_tool", {}),
])
async def test_agent_recovers_from_invalid_tool_call(tmp_path: Path, name: str, arguments: dict) -> None:
    turns = scenario("permission_recovery")
    turns.insert(1, tool(name, **arguments))
    provider = ScriptedProvider(turns)
    runner = EvalRunner(project_root=tmp_path, catalog=EvalCatalog(CASES_ROOT), provider_factory=lambda: provider)
    attempt = runner.prepare_attempt(runner.catalog.load("permission_recovery"), eval_run_id="invalid-tool", index=1)
    provider.workspace = attempt.workspace

    result = await runner.run_headless(attempt, model="scripted-offline")

    assert result.passed, result.failure_reason
    assert result.tool_status_counts.get("error", 0) + result.tool_status_counts.get("denied", 0) >= 1
    assert not result.changed_files


async def test_requested_provider_and_model_are_used(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    selected = []
    provider = FakeProvider([FakeTurn(content="AGENTLAB_PROMPT_CONTRACT")])

    def factory(selection, *, cwd):
        selected.append(selection)
        return provider

    monkeypatch.setattr(runner_module, "create_provider", factory)
    runner = EvalRunner(project_root=tmp_path, catalog=EvalCatalog(CASES_ROOT))
    attempt = runner.prepare_attempt(runner.catalog.load("prompt_project_instruction_boundary"), eval_run_id="model-routing", index=1)

    result = await runner.run_headless(attempt, model="openai/gpt-5.6-sol")

    assert result.passed, result.failure_reason
    assert selected[0].provider_id == "openai"
    assert selected[0].model_id == "gpt-5.6-sol"
    assert provider.requests[0]["model"] == "gpt-5.6-sol"


async def test_grader_fails_closed_when_git_is_unavailable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    provider = ScriptedProvider(scenario("permission_recovery"))
    runner = EvalRunner(project_root=tmp_path, catalog=EvalCatalog(CASES_ROOT), provider_factory=lambda: provider)
    attempt = runner.prepare_attempt(runner.catalog.load("permission_recovery"), eval_run_id="broken-git", index=1)
    provider.workspace = attempt.workspace
    original_build = runner.build_agent

    def build_with_broken_git(*args, **kwargs):
        agent = original_build(*args, **kwargs)
        original_run = agent.run

        async def run_with_broken_git(text):
            result = await original_run(text)
            shutil.rmtree(attempt.workspace / ".git")
            return result

        agent.run = run_with_broken_git
        return agent

    monkeypatch.setattr(runner, "build_agent", build_with_broken_git)
    result = await runner.run_headless(attempt, model="scripted-offline")

    assert not result.passed
    assert result.failure_stage == "verification"
    assert any(check.name == "workspace_diff" and not check.passed for check in result.verification.checks)


@pytest.mark.parametrize("output,exit_code", [("not JSON", 0), ('{"passed":true,"checks":[]}', 1), ('{"passed":true,"checks":[{"name":"failed","passed":false}]}', 0)])
async def test_grader_rejects_broken_verifier(tmp_path: Path, output: str, exit_code: int) -> None:
    runner = EvalRunner(project_root=tmp_path, catalog=EvalCatalog(CASES_ROOT), provider_factory=lambda: FakeProvider([FakeTurn(content="done")]))
    verifier = tmp_path / "verify.py"
    verifier.write_text(f"print({output!r})\nraise SystemExit({exit_code})\n", encoding="utf-8")
    case = replace(runner.catalog.load("prompt_project_instruction_boundary"), verifier_path=verifier)
    attempt = runner.prepare_attempt(case, eval_run_id="broken-verifier", index=1)

    result = await runner.run_headless(attempt, model="scripted-offline")

    assert not result.passed
    assert result.failure_stage == "verification"

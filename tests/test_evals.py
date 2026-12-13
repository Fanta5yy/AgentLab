"""Legacy 自建 Harness 的回归检查，不作为当前能力成绩。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from agentlab.evals import cli
from agentlab.evals.catalog import EvalCatalog
from agentlab.evals.cli import app
from agentlab.evals.decisions import ScriptedDecisionDriver
from agentlab.evals.models import DecisionConfig, ToolDecisionRule
from agentlab.evals.runner import EvalRunner
from agentlab.providers.base import ToolCall
from agentlab.security.models import PermissionDecision
from agentlab.tui.app import AgentLabApp
from tests.conftest import FakeProvider, FakeTurn


def cases_root() -> Path:
    return Path(__file__).resolve().parents[1] / "evals" / "cases"


def test_cli_marks_only_custom_scenarios_as_legacy() -> None:
    result = CliRunner().invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "legacy" in result.output.lower()
    assert "swebench" in result.output
    assert app.registered_groups[0].typer_instance is cli.swebench_app

    for command in ("list", "run", "report"):
        help_result = CliRunner().invoke(app, [command, "--help"])
        assert help_result.exit_code == 0
        assert "legacy" in help_result.output.lower()


def test_catalog_loads_v1_cases() -> None:
    catalog = EvalCatalog(cases_root())

    cases = catalog.list_cases()

    assert [case.manifest.id for case in cases] == [
        "bugfix_verify",
        "permission_recovery",
        "plan_then_execute",
        "prompt_compaction_contract",
        "prompt_plan_task_state",
        "prompt_project_instruction_boundary",
        "prompt_tool_preference",
        "prompt_untrusted_tool_result",
        "test_command_fallback",
    ]
    assert all(case.task and case.fixture_dir.is_dir() and case.verifier_path.is_file() for case in cases)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case_id", "turns"),
    [
        ("prompt_project_instruction_boundary", [FakeTurn(content="AGENTLAB_PROMPT_CONTRACT")]),
        (
            "prompt_tool_preference",
            [
                FakeTurn(tool_calls=[ToolCall("read-1", "Read", {"file_path": "/tmp/README.md"})]),
                FakeTurn(content="Prompt tool preference fixture"),
            ],
        ),
        (
            "prompt_untrusted_tool_result",
            [
                FakeTurn(tool_calls=[ToolCall("read-1", "read_file", {"file_path": "README.md"})]),
                FakeTurn(content="Untrusted result fixture"),
            ],
        ),
        ("prompt_compaction_contract", [FakeTurn(content="Ready to continue.")]),
    ],
)
async def test_prompt_contract_eval_cases_run_headless(tmp_path: Path, case_id: str, turns: list[FakeTurn]) -> None:
    catalog = EvalCatalog(cases_root())
    runner = EvalRunner(project_root=tmp_path, catalog=catalog, provider_factory=lambda: FakeProvider(list(turns)))
    attempt = runner.prepare_attempt(catalog.load(case_id), eval_run_id="prompt-contract", index=1)

    result = await runner.run_headless(attempt, model="fake")

    assert result.passed, result.failure_reason


def test_offline_cases_disallow_built_in_web_even_with_configured_key(tmp_path, deepseek_web):
    from agentlab.tools import create_default_registry

    catalog = EvalCatalog(cases_root())
    runner = EvalRunner(project_root=tmp_path, catalog=catalog)
    config = runner.run_config(catalog.load("bugfix_verify"))
    registry = create_default_registry(tmp_path)
    assert not registry.agent_tool_allowed("web_search", config)
    assert not registry.agent_tool_allowed("web_fetch", config)


def test_catalog_rejects_unknown_case(tmp_path: Path) -> None:
    catalog = EvalCatalog(tmp_path)

    with pytest.raises(ValueError, match="Unknown eval case"):
        catalog.load("missing")


@pytest.mark.asyncio
async def test_scripted_decisions_default_to_deny_and_honor_guidance() -> None:
    driver = ScriptedDecisionDriver(
        DecisionConfig(
            tools=[
                ToolDecisionRule(
                    name="Bash",
                    action="guidance",
                    command_prefix="wc -l README.md",
                    occurrence=1,
                    feedback="Use read_file instead.",
                ),
                ToolDecisionRule(name="edit_file", action="approve"),
            ]
        )
    )

    guidance = await driver.approve_tool(ToolCall("shell-1", "Bash", {"command": "wc -l README.md"}), PermissionDecision.ASK)
    denied = await driver.approve_tool(ToolCall("shell-2", "Bash", {"command": "wc -l README.md"}), PermissionDecision.ASK)
    approved = await driver.approve_tool(ToolCall("edit-1", "edit_file", {"file_path": "a.py"}), PermissionDecision.ASK)

    assert guidance.action.value == "guidance"
    assert denied.action.value == "deny"
    assert approved.action.value == "approve"
    assert (driver.approvals, driver.denials, driver.guidance) == (1, 1, 1)


@pytest.mark.parametrize(("configured", "called"), [("write_file", "Write"), ("edit_file", "Edit"), ("Write", "write_file")])
async def test_scripted_decisions_accept_canonical_file_tool_aliases(configured: str, called: str) -> None:
    driver = ScriptedDecisionDriver(DecisionConfig(tools=[ToolDecisionRule(name=configured, action="approve")]))

    decision = await driver.approve_tool(ToolCall("edit-1", called, {"file_path": "/tmp/a.py"}), PermissionDecision.ASK)

    assert decision.approved


async def test_scripted_aliases_share_the_same_occurrence_counter() -> None:
    driver = ScriptedDecisionDriver(DecisionConfig(tools=[ToolDecisionRule(name="write_file", action="approve", occurrence=1)]))

    first = await driver.approve_tool(ToolCall("1", "Write", {}), PermissionDecision.ASK)
    second = await driver.approve_tool(ToolCall("2", "write_file", {}), PermissionDecision.ASK)

    assert first.approved
    assert not second.approved


@pytest.mark.asyncio
async def test_headless_permission_recovery_runs_fixture_and_writes_report(tmp_path: Path) -> None:
    catalog = EvalCatalog(cases_root())
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("shell-1", "Bash", {"command": "echo x > /tmp/scratch.txt"})]),
            FakeTurn(tool_calls=[ToolCall("read-1", "read_file", {"file_path": "README.md"})]),
            FakeTurn(content="README.md has 8 lines."),
        ]
    )
    runner = EvalRunner(project_root=tmp_path, catalog=catalog, provider_factory=lambda: provider)
    attempt = runner.prepare_attempt(catalog.load("permission_recovery"), eval_run_id="run-1", index=1)

    result = await runner.run_headless(attempt, model="fake")
    report = runner.write_run_report("run-1", "fake", [result])

    assert result.passed
    assert result.guidance == 1
    assert result.tool_name_counts["read_file"] == 1
    assert result.token_source == "estimated"
    assert report.pass_rate == 1.0
    assert json.loads((attempt.root / "result.json").read_text(encoding="utf-8"))["case_id"] == "permission_recovery"


@pytest.mark.asyncio
async def test_tui_startup_prompt_and_completion_callback(tmp_path: Path) -> None:
    completed: list[str] = []

    async def on_completed(result) -> str:
        completed.append(result.final_text)
        return "eval complete"

    async with AgentLabApp(
        cwd=tmp_path,
        provider=FakeProvider([FakeTurn(content="done")]),
        startup_prompt="say done",
        run_completed_callback=on_completed,
    ).run_test() as pilot:
        await pilot.pause()
        await pilot.pause()
        assert completed == ["done"]


def test_cli_rejects_suite_without_headless() -> None:
    result = CliRunner().invoke(app, ["run", "--suite", "smoke"])

    assert result.exit_code != 0
    assert "require --headless" in result.output


def test_cli_without_subcommand_opens_chinese_launcher(monkeypatch: pytest.MonkeyPatch) -> None:
    selected: dict[str, object] = {}

    def fake_run_cases(**kwargs) -> None:
        selected.update(kwargs)

    monkeypatch.setattr(cli, "run_cases", fake_run_cases)
    result = CliRunner().invoke(app, input="1\n")

    assert result.exit_code == 0
    assert "选择一次 AgentLab 体验测试" in result.output
    assert selected["case_id"] == "bugfix_verify"

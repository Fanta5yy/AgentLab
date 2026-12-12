"""Legacy live_eval 的单元与回归检查，不代表真实模型能力成绩。"""

from __future__ import annotations

import asyncio
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from agentlab.core.models import AgentRunConfig, UsageInfo
from agentlab.evals.live_eval.budget import BudgetStopped, MeteredProvider
from agentlab.evals.live_eval.catalog import LiveCatalog
from agentlab.evals.live_eval.cli import app
from agentlab.evals.live_eval.grading import grade, mechanism_checks
from agentlab.evals.live_eval.models import LiveConfig
from agentlab.evals.live_eval.runner import Decisions, LiveRunner
from agentlab.evals.live_eval.runner import TEST_COMMAND
from agentlab.core.subagent import WORKSPACE_READ_TOOLS
from agentlab.evals.live_eval.workspace import changes, prepare
from agentlab.providers import LLMProvider, ProviderResponse, ToolCall
from agentlab.providers.deepseek import DeepSeekProvider
from agentlab.providers.openai import OpenAIProvider


def config(**kwargs):
    return LiveConfig(input_price=2, output_price=8, cache_price=0.04, currency="CNY", max_cost=2, max_run_cost=10,
                      price_source="test-only rates", **kwargs)


@pytest.mark.parametrize("case", LiveCatalog().list(), ids=lambda case: case.spec.id)
async def test_fixtures_are_reproducible_and_baselines_fail(tmp_path, case):
    workspace = tmp_path / "workspace"
    sha = prepare(case, tmp_path / "repo", workspace)
    assert (workspace / ".git").is_file(), "Must use a real worktree"
    assert not (workspace / "hidden_tests.py").exists()
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    verdict = await grade(case, workspace, artifacts, 10)
    assert verdict["kind"] == "task_failure", verdict
    assert not verdict["passed"]
    again = tmp_path / "again"
    assert prepare(case, tmp_path / "repo2", again) == sha
    assert changes(again, sha) == ("", [])


@pytest.mark.parametrize("mutation", ["tracked", "new", "ignored", "committed"])
def test_diff_cannot_hide_changes(tmp_path, mutation):
    case = LiveCatalog().load("bugfix")
    workspace = tmp_path / "workspace"
    sha = prepare(case, tmp_path / "repo", workspace)
    target = "intervals.py" if mutation == "tracked" else "forbidden.py"
    (workspace / target).write_text("bad change\n")
    if mutation == "ignored":
        (tmp_path / "repo/.git/info/exclude").write_text("forbidden.py\n")
    if mutation == "committed":
        from agentlab.evals.live_eval.workspace import git
        git(workspace, "add", "-A")
        tree = git(workspace, "write-tree").strip()
        commit = git(workspace, "commit-tree", tree, "-p", sha, input="bad\n").strip()
        git(workspace, "update-ref", "HEAD", commit)
    diff, paths = changes(workspace, sha)
    assert target in paths and "bad change" in diff


@pytest.mark.parametrize("text", ["print('not JSON')", "print('{\"passed\":true,\"tests\":0}')", "raise RuntimeError('broken grader')"])
async def test_broken_grader_never_passes(tmp_path, text):
    case = LiveCatalog().load("bugfix")
    root = tmp_path / "case"
    root.mkdir()
    (root / "hidden_tests.py").write_text(text)
    broken = replace(case, root=root)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    verdict = await grade(broken, workspace, artifacts, 5)
    assert verdict["kind"] == "evaluator_error" and not verdict["passed"]


class CountingProvider(LLMProvider):
    def __init__(self, usage=UsageInfo(input_tokens=100, output_tokens=20)):
        self.usage, self.requests = usage, []

    async def complete(self, messages, tools, model):
        return ProviderResponse("unit test only", [], usage=self.usage)

    async def complete_with_config(self, messages, tools, model, run_config=None):
        self.requests.append(run_config)
        await asyncio.sleep(0)
        return await self.complete(messages, tools, model)


async def test_all_provider_calls_share_budget(tmp_path):
    inner = CountingProvider()
    meter = MeteredProvider(inner, config(max_model_calls=2), "test-model", lambda _: None, asyncio.Event())
    await asyncio.gather(meter.complete([], [], "test-model"), meter.complete_compaction([], model="test-model"))
    with pytest.raises(BudgetStopped):
        await meter.complete([], [], "test-model")
    assert meter.calls == 2 and meter.input_tokens == 200 and meter.output_tokens == 40
    assert all(request.request_max_output_tokens == 4096 for request in inner.requests)


async def test_unknown_usage_freezes_future_paid_requests():
    unsafe = asyncio.Event()
    meter = MeteredProvider(CountingProvider(None), config(), "test", lambda _: None, unsafe)
    with pytest.raises(BudgetStopped):
        await meter.complete([], [], "test")
    assert unsafe.is_set() and not meter.usage_complete
    with pytest.raises(BudgetStopped):
        await meter.complete([], [], "test")
    assert meter.calls == 1


async def test_budget_denial_occurs_before_api_request():
    inner = CountingProvider()
    meter = MeteredProvider(inner, config(max_total_tokens=1), "test", lambda _: None, asyncio.Event())
    with pytest.raises(BudgetStopped):
        await meter.complete([], [], "test")
    assert not inner.requests and meter.calls == 0


async def test_dry_run_does_not_construct_provider(tmp_path, monkeypatch):
    from agentlab.evals.live_eval import runner as module
    monkeypatch.setattr(module, "create_provider", lambda *_args, **_kwargs: pytest.fail("No API in dry-run"))
    runner = LiveRunner(project_root=tmp_path)
    report, root = await runner.run(LiveConfig(), live=False)
    assert report.passed == report.executed == 0 and report.total == 5
    assert all(result.status == "not_run" for result in report.results)
    assert (root / "report.md").exists()
    assert json.loads((root / "report.json").read_text())["kind"] == "live_eval"


def test_normal_permissions_and_sandbox_remain_enabled(tmp_path):
    runner = LiveRunner(project_root=tmp_path)
    case = runner.catalog.load("plan")
    settings = runner.run_config(case, config(), None, tmp_path)
    assert settings.permission_context.mode.value == "plan"
    assert not settings.permission_context.dangerous_bypass
    assert settings.shell_config.enabled and not settings.shell_config.allow_unsandboxed_fallback
    assert str(runner.catalog.root) in settings.shell_config.filesystem.deny_read
    assert WORKSPACE_READ_TOOLS <= set(settings.agent_tool_allowlist)


async def test_plan_approval_requires_clean_workspace(tmp_path):
    case = LiveCatalog().load("plan")
    workspace = tmp_path / "workspace"
    baseline = prepare(case, tmp_path / "repo", workspace)
    decisions = Decisions(case, workspace, baseline)
    assert (await decisions.review_plan({"markdown": "具体计划"})).decision.value == "approve_default"
    (workspace / "app/names.py").write_text("early edit")
    assert (await decisions.review_plan({"markdown": "具体计划"})).decision.value == "cancel"
    assert (await decisions.approve(ToolCall("1", "Bash", {"command": "curl https://example.org"}), None)).action.value == "deny"
    assert (await decisions.approve(ToolCall("2", "Bash", {"command": TEST_COMMAND + " 2>&1"}), None)).action.value == "approve"
    assert (await decisions.approve(ToolCall("3", "Bash", {"command": TEST_COMMAND + " || true"}), None)).action.value == "deny"


def test_mechanism_cannot_be_satisfied_by_final_text():
    for case in LiveCatalog().list():
        checks = mechanism_checks(case, [], 0)
        assert not all(checks.values())


def test_multi_agent_requires_successful_foreground_handoff_and_child_usage():
    case = LiveCatalog().load("multi_agent")
    event = {"event": "tool_finished", "payload": {"name": "Agent", "status": "ok", "metadata": {"background": False, "status": "ok"}}}
    assert mechanism_checks(case, [event], 2)["child_result_joined"]
    assert not mechanism_checks(case, [event], 0)["real_child_model_call"]
    event["payload"]["metadata"]["status"] = "partial"
    assert not mechanism_checks(case, [event], 2)["child_result_joined"]


@pytest.mark.parametrize("mutation", ["syntax", "missing", "assertion"])
async def test_agent_code_errors_are_task_failures(tmp_path, mutation):
    case = LiveCatalog().load("bugfix")
    workspace = tmp_path / "workspace"
    prepare(case, tmp_path / "repo", workspace)
    if mutation == "missing":
        (workspace / "intervals.py").unlink()
    elif mutation == "syntax":
        (workspace / "intervals.py").write_text("def broken(:\n")
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    verdict = await grade(case, workspace, artifacts, 10)
    assert verdict["kind"] == "task_failure", verdict


async def test_shell_cannot_read_hidden_tests(tmp_path):
    import shlex
    from agentlab.shell_sandbox import SeatbeltBackend
    from agentlab.session_runtime import SessionRuntime
    from agentlab.tools import create_default_registry
    from agentlab.tools.base import ToolExecutionContext
    if not SeatbeltBackend().status().available:
        pytest.skip("正式 Seatbelt 沙箱不可用")
    runner = LiveRunner(project_root=tmp_path)
    case = runner.catalog.load("bugfix")
    workspace = tmp_path / "workspaces" / "bugfix"
    prepare(case, tmp_path / "repos" / "bugfix", workspace)
    settings = runner.run_config(case, config(), None, tmp_path)
    store = SessionRuntime(workspace, storage_home=tmp_path / "session-home")
    try:
        registry = create_default_registry(workspace)
        result = await registry.run_validated("Bash", {"command": "cat " + shlex.quote(str(case.root / "hidden_tests.py"))},
            ToolExecutionContext(cwd=workspace, session=store, permission_mode=settings.permission_context.mode, run_config=settings))
        assert result.status.value != "ok"
        assert "class HiddenTests" not in result.content
    finally:
        store.close()


@pytest.mark.parametrize("field,value", [("concurrency", 0), ("repeat", 0), ("max_cost", float("inf")), ("input_price", -1)])
def test_invalid_configuration(field, value):
    with pytest.raises(ValidationError):
        LiveConfig(**{field: value})


def test_independent_cli():
    result = CliRunner().invoke(app, ["list"])
    assert result.exit_code == 0
    assert all(case.spec.id in result.stdout for case in LiveCatalog().list())


@pytest.mark.parametrize("command", [[], ["list"], ["doctor"], ["check"], ["run"]])
def test_cli_help_marks_live_eval_as_legacy(command):
    result = CliRunner().invoke(app, [*command, "--help"])
    assert result.exit_code == 0
    assert "legacy" in result.output.lower()


def test_transport_output_cap_is_opt_in():
    deepseek = DeepSeekProvider("test-only")
    openai = OpenAIProvider("test-only")
    settings = AgentRunConfig(request_max_output_tokens=1234)
    assert deepseek._model_request_options("test", settings)["max_tokens"] == 1234
    assert openai._request([], [], "test", settings)["max_output_tokens"] == 1234
    assert "max_tokens" not in deepseek._model_request_options("test", AgentRunConfig())
    assert "max_output_tokens" not in openai._request([], [], "test", AgentRunConfig())

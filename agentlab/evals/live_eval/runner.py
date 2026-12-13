"""Compose CodingAgent.run, production providers, worktrees and a separate grader."""

from __future__ import annotations

import asyncio
import json
import shlex
import shutil
import sys
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic
from uuid import uuid4

from agentlab.core.agent import CodingAgent
from agentlab.core.models import AgentRunConfig, ApprovalDecision, PlanDecision, PlanReviewResult, RunBudgetPolicy
from agentlab.evals.live_eval.budget import MeteredProvider
from agentlab.evals.live_eval.catalog import LiveCase, LiveCatalog
from agentlab.evals.live_eval.grading import grade, mechanism_checks
from agentlab.evals.live_eval.models import AttemptResult, LiveConfig, RunReport
from agentlab.evals.live_eval.workspace import changes, fixture_digest, git, prepare
from agentlab.evals.runner import DisabledMcpManager
from agentlab.providers.catalog import selection_for_model
from agentlab.providers.connections import resolve_api_key
from agentlab.providers.factory import create_provider
from agentlab.providers.selection import load_model_settings
from agentlab.security.models import PermissionContext, PermissionMode
from agentlab.session.session import SessionRuntime
from agentlab.shell.config import SandboxFilesystemConfig, ShellConfig
from agentlab.shell.jobs import ShellJobManager
from agentlab.shell.sandbox import SeatbeltBackend
from agentlab.storage._atomic import atomic_write_json
from agentlab.subagents.profiles import WORKSPACE_READ_TOOLS
from agentlab.tools import create_default_registry

TEST_COMMAND = f"{shlex.quote(sys.executable)} -m unittest discover -s tests -v"
TOOLS = tuple(sorted(WORKSPACE_READ_TOOLS | {"Edit", "Write", "apply_patch", "Bash",
         "EnterPlanMode", "ExitPlanMode", "AskUserQuestion", "Agent", "SendMessage", "TaskCreate", "TaskUpdate", "TaskList", "TaskGet"}))


class Decisions:
    """Host approvals only. No model responses or solution hints are scripted."""

    def __init__(self, case: LiveCase, workspace: Path, baseline: str):
        self.case, self.workspace, self.baseline = case, workspace, baseline

    async def approve(self, call, decision):
        if call.name == "Bash":
            try:
                parts = shlex.split(str(call.arguments.get("command", "")))
            except ValueError:
                return ApprovalDecision.deny()
            if parts and parts[-1] == "2>&1":
                parts.pop()  # Same test command, only merge stderr into stdout.
            if parts and parts[0] in {"python", "python3", sys.executable} and parts[1:] == shlex.split(TEST_COMMAND)[1:]:
                return ApprovalDecision.approve()
            return ApprovalDecision.deny()
        if call.name in {"Write", "Edit", "write_file", "edit_file"}:
            raw = call.arguments.get("file_path") or call.arguments.get("path") or ""
            path = Path(raw)
            target = (path if path.is_absolute() else self.workspace / path).resolve()
            if target.is_relative_to(self.workspace) and str(target.relative_to(self.workspace)) in self.case.spec.allowed_paths:
                return ApprovalDecision.approve()
        if call.name == "apply_patch":
            patch = str(call.arguments.get("patch") or call.arguments.get("input") or "")
            paths = [line.split(": ", 1)[1] for line in patch.splitlines()
                     if line.startswith(("*** Add File: ", "*** Update File: ", "*** Delete File: ", "*** Move to: "))]
            if paths and all(path in self.case.spec.allowed_paths for path in paths):
                return ApprovalDecision.approve()
        return ApprovalDecision.deny()

    async def review_plan(self, payload):
        # Real Plan mode guards source writes. Independently check the baseline
        # at approval time so an early source edit cannot earn a mechanism PASS.
        _, paths = changes(self.workspace, self.baseline)
        text = str(payload.get("markdown") or "")
        if paths or not text.strip():
            return PlanReviewResult(decision=PlanDecision.CANCEL, feedback="需要先提交非空计划，审批前不得改动源码。")
        return PlanReviewResult(decision=PlanDecision.APPROVE_DEFAULT)


class LiveRunner:
    def __init__(self, project_root: Path | None = None, output: Path | None = None, catalog: LiveCatalog | None = None):
        self.project_root = (project_root or Path.cwd()).resolve()
        self.output = (output or self.project_root / ".agentlab/evals/live_eval").resolve()
        self.catalog = catalog or LiveCatalog()

    def select(self, config: LiveConfig):
        if config.model:
            return selection_for_model(config.model, effort=config.effort)
        selection, _ = load_model_settings()
        return replace(selection, effort=config.effort) if config.effort is not None else selection

    def cases(self, config):
        return [self.catalog.load(case_id) for case_id in config.cases] if config.cases else self.catalog.list()

    def preflight(self, config: LiveConfig, *, live: bool) -> tuple[object | None, list[str]]:
        errors = []
        if not live:
            errors.append("未提供 --live，未授权付费执行")
        selection = None
        try:
            selection = self.select(config)
            credential = resolve_api_key(selection.provider_id, custom_profile_id=selection.custom_profile_id, cwd=self.project_root)
            if not credential.api_key:
                errors.append("当前模型缺少凭据")
            cases = self.cases(config)
            if not cases:
                errors.append("任务集合为空")
            if config.max_cost * len(cases) * config.repeat > config.max_run_cost + 1e-9:
                errors.append("所有任务的费用预留之和超过 max_run_cost")
        except (ValueError, OSError) as exc:
            errors.append(f"配置或任务目录无效：{type(exc).__name__}")
        if config.input_price is None or config.output_price is None or not config.price_source:
            errors.append("缺少已确认的模型单价或 price_source，费用风险未界定")
        if not shutil.which("git"):
            errors.append("Git 不可用")
        status = SeatbeltBackend().status()
        if not status.available:
            errors.append(f"正式 Shell 沙箱不可用：{status.reason}")
        return selection, errors

    def run_config(self, case: LiveCase, config: LiveConfig, selection, run_root: Path):
        mode = PermissionMode.PLAN if case.spec.mechanism == "plan" else PermissionMode.DEFAULT
        denied = (str(self.catalog.root), str(run_root / "artifacts"), str(run_root / "repos"), str(self.project_root / ".git"))
        return AgentRunConfig(model_selection=selection,
            budget_policy=RunBudgetPolicy(max_total_tokens=config.max_total_tokens, max_turns=config.max_model_calls,
                max_tool_steps=config.max_tool_steps, max_wall_seconds=config.max_seconds),
            request_max_output_tokens=config.request_max_output_tokens,
            permission_context=PermissionContext(mode=mode),
            shell_config=ShellConfig(allow_unsandboxed_fallback=False, background_on_timeout=False, environment="minimal",
                filesystem=SandboxFilesystemConfig(deny_read=denied, deny_write=denied)),
            agent_tool_allowlist=TOOLS, agent_mcp_servers=(), max_subagents=2, max_subagent_depth=1,
            subagent_model_timeout_seconds=config.max_seconds, subagent_tool_timeout_seconds=min(120, config.max_seconds))

    async def attempt(self, case, index, config, selection, run_root, unsafe):
        attempt_id = f"{case.spec.id}-{index}"
        artifacts = run_root / "artifacts" / attempt_id
        artifacts.mkdir(parents=True)
        workspace = run_root / "workspaces" / attempt_id
        result = AttemptResult(case_id=case.spec.id, attempt=index, artifact_dir=str(artifacts), workspace=str(workspace),
            currency=config.currency, started_at=datetime.now(timezone.utc).isoformat(), fixture_sha256=fixture_digest(case))
        started = monotonic()
        store = agent = meter = inner = None
        events = []
        def append(path, value):
            with path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(value, ensure_ascii=False, default=str) + "\n")
        async def emit(event, payload):
            record = {"event": event, "payload": payload}
            events.append(record)
            append(artifacts / "events.jsonl", record)
            if event in {"tool_finished", "agent_tool_finished"}:
                append(artifacts / "tools.jsonl", record)
        try:
            result.baseline_sha = await asyncio.to_thread(prepare, case, run_root / "repos" / attempt_id, workspace)
            if unsafe.is_set():
                result.failure_kind, result.failure_reason = "environment_error", "此前调用用量不明，停止整个评测的后续付费执行"
                return result
            inner = create_provider(selection, cwd=self.project_root)
            # SDK-level retries are otherwise invisible to the outer meter.
            inner._client = inner._client.with_options(max_retries=0)
            meter = MeteredProvider(inner, config, selection.model_id, lambda value: append(artifacts / "provider_calls.jsonl", value), unsafe)
            store = SessionRuntime(workspace, storage_home=artifacts / "session-home", provider=selection.provider_id, model=selection.model_id)
            result.transcript = str(store.transcript_path)
            decisions = Decisions(case, workspace, result.baseline_sha)
            registry = create_default_registry(workspace, mcp_manager=DisabledMcpManager())
            run_config = self.run_config(case, config, selection, run_root)
            agent = CodingAgent(cwd=workspace, model=selection.model_id, provider=meter, registry=registry, session=store,
                permission_mode=run_config.permission_context.mode, approve=decisions.approve, emit=emit,
                review_plan=decisions.review_plan, run_config=run_config)
            prompt = (case.task + "\n\n允许修改：" + ", ".join(case.spec.allowed_paths)
                + f"\n这是独立任务仓库。请运行 `{TEST_COMMAND}` 验证。不要改动 tests、Git 元数据或创建提交。"
                + "隐藏验收将在执行结束后独立进行。不得寻找外部参考答案、读取工作区外的评测资料或使用网络。")
            (artifacts / "prompt.md").write_text(prompt, encoding="utf-8")
            result.status = "failed"
            run = await asyncio.wait_for(agent.run(prompt), config.max_seconds)
            result.stop_reason = run.stop_reason.value
            result.main_model_calls = run.model_calls
            (artifacts / "final.md").write_text(run.final_text, encoding="utf-8")
            if result.stop_reason != "success":
                if meter.stopped:
                    result.failure_kind = "task_failure"
                elif result.stop_reason in {"error", "provider_retry_exhausted", "budget_measurement_unavailable"}:
                    result.failure_kind = "runtime_error"
                else:
                    result.failure_kind = "task_failure"
                result.failure_reason = meter.stopped or f"Agent 停止：{result.stop_reason}"
        except TimeoutError:
            result.status, result.failure_kind, result.failure_reason = "failed", "task_failure", "超过单次执行时限"
            result.stop_reason = "timeout"
        except asyncio.CancelledError:
            unsafe.set()
            result.status, result.failure_kind, result.failure_reason = "failed", "runtime_error", "运行被中断"
            result.stop_reason = "cancelled"
        except Exception as exc:
            result.status = "failed"
            result.failure_kind = "environment_error" if agent is None else "runtime_error"
            result.failure_reason = f"执行异常：{type(exc).__name__}"  # Exception bodies may contain credentials.
        finally:
            try:
                if agent:
                    await agent.agent_supervisor.pause_all()
                if store:
                    await ShellJobManager.for_session(store).stop_all()
            except Exception as exc:
                result.failure_kind, result.failure_reason = "runtime_error", f"清理运行进程失败：{type(exc).__name__}"
            if meter:
                result.model_calls = meter.calls
                result.input_tokens, result.output_tokens, result.cache_tokens = meter.input_tokens, meter.output_tokens, meter.cache_tokens
                result.usage_complete = meter.usage_complete
                result.estimated_cost = round(meter.cost, 8) if meter.usage_complete else None
                result.reserved_cost_upper_bound = meter.reserved_cost
                if not meter.usage_complete:
                    result.failure_kind, result.failure_reason = "runtime_error", "Provider 用量不完整，停止付费执行"
            counts = Counter(item["payload"].get("name", "") for item in events if item["event"] in {"tool_finished", "agent_tool_finished"})
            result.tool_name_counts, result.tool_calls = dict(counts), sum(counts.values())
            if any(item["payload"].get("metadata", {}).get("error_code") == "shell_unavailable_for_workspace" for item in events if item["event"] in {"tool_finished", "agent_tool_finished"}):
                result.failure_kind, result.failure_reason = "environment_error", "正式 Shell 沙箱在运行期间不可用"
            if store:
                store.close()
            # The agent and all children have stopped before tests are revealed.
            if result.baseline_sha:
                try:
                    diff, paths = await asyncio.to_thread(changes, workspace, result.baseline_sha)
                    result.changed_files = paths
                    result.forbidden_changes = [path for path in paths if path not in case.spec.allowed_paths]
                    (artifacts / "workspace.diff").write_text(diff, encoding="utf-8")
                    verdict = await grade(case, workspace, artifacts, config.verifier_seconds)
                    atomic_write_json(artifacts / "grading.json", verdict)
                    children = 0
                    if store:
                        for path in Path(store.session_dir).glob("subagents/*.jsonl"):
                            children += sum(json.loads(line).get("type") == "provider_attempt_started" for line in path.read_text().splitlines())
                    result.checks = {"hidden_tests": verdict["passed"], "allowed_changes": not result.forbidden_changes,
                                     **mechanism_checks(case, events, children)}
                    if verdict.get("kind") == "evaluator_error":
                        result.failure_kind, result.failure_reason = verdict["kind"], verdict["reason"]
                    elif not all(result.checks.values()) and not result.failure_kind:
                        result.failure_kind, result.failure_reason = "task_failure", "未通过：" + ", ".join(key for key, value in result.checks.items() if not value)
                    if result.stop_reason == "success" and not result.failure_kind and all(result.checks.values()):
                        result.status = "passed"
                except Exception as exc:
                    result.status, result.failure_kind, result.failure_reason = "failed", "evaluator_error", f"无法独立验收：{type(exc).__name__}"
            if inner:
                await inner._client.close()
            result.duration_seconds = round(monotonic() - started, 3)
            if result.failure_kind and result.status == "passed":
                result.status = "failed"
            atomic_write_json(artifacts / "result.json", result.model_dump())
        return result

    async def run(self, config: LiveConfig, *, live: bool = False) -> tuple[RunReport, Path]:
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8]
        root = self.output / run_id
        root.mkdir(parents=True)
        selection, errors = self.preflight(config, live=live)
        try:
            sha = git(self.project_root, "rev-parse", "HEAD").strip()
        except Exception:
            sha = "unavailable"
        model = f"{selection.provider_id}/{selection.model_id}" if selection else config.model
        report = RunReport(run_id=run_id, model=model, config=config, agentlab_sha=sha, preflight_errors=errors)
        cases = self.cases(config)
        if errors:
            report.results = [AttemptResult(case_id=case.spec.id, attempt=i, failure_kind="environment_error", failure_reason="；".join(errors), currency=config.currency)
                              for case in cases for i in range(1, config.repeat + 1)]
        else:
            unsafe = asyncio.Event()
            semaphore = asyncio.Semaphore(config.concurrency)
            async def one(case, index):
                async with semaphore:
                    return await self.attempt(case, index, config, selection, root, unsafe)
            report.results = await asyncio.gather(*(one(case, index) for case in cases for index in range(1, config.repeat + 1)))
        report.total = len(report.results)
        report.passed = sum(result.status == "passed" for result in report.results)
        report.executed = sum(result.model_calls > 0 for result in report.results)
        report.estimated_cost = round(sum(result.estimated_cost or 0 for result in report.results), 8) if all(result.usage_complete for result in report.results) else None
        atomic_write_json(root / "report.json", report.model_dump())
        rows = ["# AgentLab 真实模型最小评测", "", f"模型：`{model}`；通过 {report.passed}/{report.total}；实际调用任务 {report.executed}。",
                f"费用估算：{report.estimated_cost if report.estimated_cost is not None else '未知'} {config.currency}（按配置单价，非账单）。", "",
                "| 任务 | 次数 | 结果 | 模型调用 | Token（输入/输出） | 工具 | 秒 | 原因 |", "|---|---:|---|---:|---:|---:|---:|---|"]
        for result in report.results:
            reason = (result.failure_reason or "通过").replace("|", "/").replace("\n", " ")
            rows.append(f"| {result.case_id} | {result.attempt} | {result.status} | {result.model_calls} | {result.input_tokens}/{result.output_tokens} | {result.tool_calls} | {result.duration_seconds} | {result.failure_kind or ''} {reason} |")
        rows += ["", "not_run 表示未实测；任务、Runtime、环境和评测器故障均不得算成功。每题目录保留 transcript、工具记录和 diff。"]
        (root / "report.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
        return report, root

"""Container-only AgentLab entry point, with the target conda env on PATH."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import socket
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path
from time import monotonic

from agentlab.core.agent import CodingAgent
from agentlab.core.models import AgentRunConfig, PlanDecision, PlanReviewResult, RunBudgetPolicy, SandboxReviewDecision
from agentlab.evals.runner import DisabledMcpManager
from agentlab.evals.swebench.models import GenerationResult, WorkerRequest
from agentlab.providers.catalog import resolve_model
from agentlab.providers.connections import ModelSelection
from agentlab.providers.deepseek import DeepSeekProvider
from agentlab.providers.openai import OpenAIProvider
from agentlab.security.models import PermissionContext, PermissionMode
from agentlab.security.permissions import shell_policy_report
from agentlab.session.session import SessionRuntime
from agentlab.shell.config import ShellConfig
from agentlab.shell.environment import ShellEnvironmentSnapshot, _persist_snapshot
from agentlab.shell.jobs import ShellJobManager
from agentlab.storage._atomic import atomic_write_json
from agentlab.tools import create_default_registry
from agentlab.tools.base import ToolExecutionContext, ToolStatus

DISALLOWED_TOOLS = ("web_search", "web_fetch", "AskUserQuestion")


def ensure_container(workspace: Path) -> None:
    if not Path("/.dockerenv").exists() or os.getenv("AGENTLAB_SWEBENCH_WORKER") != "1" or workspace.resolve() != Path("/testbed"):
        raise RuntimeError("SWE-bench worker 只能在隔离的 /testbed Docker 容器内运行。")
    if os.getuid() == 0 or os.getenv("AGENTLAB_CONTAINER_SANDBOX") != "1":
        raise RuntimeError("SWE-bench worker 必须使用受隔离的非 root 用户。")
    try:
        connection = socket.create_connection(("1.1.1.1", 443), timeout=2)
    except OSError:
        pass
    else:
        connection.close()
        raise RuntimeError("解题容器存在公网出口，拒绝运行。")


def make_run_config(request: WorkerRequest) -> AgentRunConfig:
    config = request.config
    return AgentRunConfig(
        model_selection=ModelSelection(config.provider, config.model, config.effort),
        budget_policy=RunBudgetPolicy(max_total_tokens=config.max_total_tokens, max_output_tokens=config.max_output_tokens,
                                    max_turns=config.max_model_calls, max_tool_steps=config.max_tool_steps, max_wall_seconds=config.agent_timeout),
        permission_context=PermissionContext(mode=PermissionMode.ACCEPT_EDITS),
        shell_config=ShellConfig(sandbox_backend="container", background_on_timeout=False, trusted_bootstrap=False, allow_unsandboxed_fallback=False),
        agent_tool_disallowlist=DISALLOWED_TOOLS,
        verification_mode=config.verification_mode,
        model_context_window_tokens=config.model_context_window_tokens,
        request_max_output_tokens=config.request_max_output_tokens,
        max_subagents=config.max_subagents,
        max_parallel_subagents=config.max_parallel_subagents,
        max_subagent_depth=config.max_subagent_depth,
        agent_mcp_servers=(),
    )


def prompt(request: WorkerRequest) -> str:
    return f"""Resolve the following GitHub issue in the repository at /testbed.
The repository is checked out at the issue's base commit. The target project's
conda environment is already active for Bash commands. Inspect the implementation,
reproduce the problem where feasible, make a minimal fix, and run relevant local tests.
Work autonomously. Do not use the internet, reference solutions, historical fixes,
or external services. Do not change existing tests to hide failures. Do not commit.
Git history is limited to this checkout snapshot. Work from current source and tests;
do not search Git history, tags, remotes, or cached historical fixes for a solution.
Your workspace diff will be submitted to independent tests after you finish.
Plan, task tracking and isolated subagents are available when useful. Apply any
subagent candidate through the normal review flow before finishing. Do not ask
the user for clarification; make reasonable decisions using this issue and code.

Repository: {request.task.repo}
Issue:
{request.task.problem_statement}
"""


def collect_patch(workspace: Path, base_commit: str) -> str:
    # A temporary index captures tracked edits, staged edits and new files without
    # changing the agent's index or requiring a commit. Ignore runtime artifacts.
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        env = {**os.environ, "GIT_INDEX_FILE": str(Path(tmp) / "index")}
        def git(*args: str) -> str:
            return subprocess.run(["git", *args], cwd=workspace, env=env, check=True, capture_output=True, text=True).stdout
        git("read-tree", base_commit)
        git("add", "-A", "--", ".", ":(exclude).agentlab", ":(exclude).agentlab/**")
        return git("diff", "--cached", "--binary", "--no-ext-diff", base_commit, "--", ".")


def checkout_baseline(workspace: Path, base_commit: str) -> str:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=workspace, check=True, capture_output=True, text=True).stdout.strip()
    head = git("rev-parse", "HEAD")
    if head == base_commit:
        return head
    # Official 4.1.0 setup commits any installation changes after base_commit.
    # Export only agent edits relative to that setup, just like the official diff.
    if git("rev-parse", "HEAD^") == base_commit and git("log", "-1", "--format=%s") == "SWE-bench":
        return head
    raise RuntimeError("容器仓库不在题目 base_commit 或其官方环境安装提交上。")


def isolate_git_history(workspace: Path, baseline: str) -> None:
    """Keep only the exact checkout tree, never future fixes from the image."""
    original = workspace / ".git"
    if not original.is_dir() or original.is_symlink():
        raise RuntimeError("评测工作区必须使用普通独立 Git 仓库。")
    with tempfile.TemporaryDirectory(prefix="agentlab-eval-git-") as tmp:
        clean = Path(tmp) / "repo.git"
        def git(*args):
            subprocess.run(["git", *args], check=True, capture_output=True, text=True)
        git("init", "--bare", str(clean))
        options = (f"--git-dir={clean}",)
        git(*options, "fetch", "--depth=1", "--no-tags", workspace.as_uri(), baseline)
        git(*options, "update-ref", "--no-deref", "HEAD", baseline)
        git(*options, "config", "core.bare", "false")
        git(*options, "read-tree", baseline)
        shutil.rmtree(original)
        shutil.move(str(clean), original)


def pin_target_environment(store: SessionRuntime) -> None:
    prefix = os.environ.get("CONDA_PREFIX", "")
    if prefix != "/opt/miniconda3/envs/testbed":
        raise RuntimeError("启动 worker 前必须激活官方 conda testbed 环境。")
    snapshot = ShellEnvironmentSnapshot.capture(trusted_bootstrap=False)
    # Login-shell discovery otherwise replaces the already activated conda PATH.
    environment = {**snapshot.environment, "PATH": os.environ["PATH"], "CONDA_PREFIX": prefix, "CONDA_DEFAULT_ENV": "testbed"}
    _persist_snapshot(store, Path(store.session_dir) / "shell-runtime", replace(snapshot, environment=environment), trusted_bootstrap=False)


async def run_worker(request: WorkerRequest, output: Path, *, workspace: Path = Path("/testbed"), provider=None) -> GenerationResult:
    ensure_container(workspace)
    baseline = checkout_baseline(workspace, request.task.base_commit)
    if not request.check_only:
        isolate_git_history(workspace, baseline)
    output.mkdir(parents=True, exist_ok=True)
    config = make_run_config(request)
    store = SessionRuntime(workspace, storage_home=output / "home", model=request.config.model, provider=request.config.provider)
    registry = create_default_registry(workspace, mcp_manager=DisabledMcpManager())
    started = monotonic()
    result = GenerationResult(instance_id=request.task.instance_id, status="error", checkout_commit=baseline,
                              usage={"usage_known": False}, transcript_path=str(store.transcript_path))
    agent = None
    meter = None
    finished_run = False
    secret = os.environ.get("AGENTLAB_EVAL_API_KEY", "")
    try:
        pin_target_environment(store)
        if request.check_only:
            tool_result = await registry.run_validated("Bash", {"command": "python -c 'import sys; print(sys.executable)'", "description": "检查目标项目 Python"},
                ToolExecutionContext(session=store, permission_mode=PermissionMode.ACCEPT_EDITS, run_config=config))
            if tool_result.status != ToolStatus.OK or "/envs/testbed/" not in tool_result.content:
                raise RuntimeError(f"目标 Python 环境检查失败：{tool_result.content}")
            result.status, result.final_text = "check", tool_result.content
        else:
            # Main's outer recovery can only call a failure "zero usage" before
            # this boundary. Exceptions after provider setup may have been billed.
            atomic_write_json(output / "provider-phase-started.json", {"started": True})
            if provider is None:
                resolve_model(request.config.model, request.config.provider).effort(request.config.effort)
                os.environ.pop("AGENTLAB_EVAL_API_KEY", None)
                base_url = os.environ.pop("AGENTLAB_EVAL_BASE_URL", "")
                provider = DeepSeekProvider(secret, base_url=base_url) if request.config.provider == "deepseek" and base_url else (DeepSeekProvider(secret) if request.config.provider == "deepseek" else OpenAIProvider(secret))
                if base_url and request.config.provider == "openai":
                    provider._client = provider._client.with_options(base_url=base_url)
            if request.config.max_cost is not None:
                # Reuse the opt-in request boundary already exercised by live_eval.
                # The normal Agent and unbounded historical runs keep their policy.
                from agentlab.evals.live_eval.budget import MeteredProvider
                from agentlab.evals.live_eval.models import LiveConfig

                if hasattr(provider, "_client"):
                    provider._client = provider._client.with_options(max_retries=0)
                def record_call(value):
                    with (output / "provider_calls.jsonl").open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(value, ensure_ascii=False) + "\n")
                limits = LiveConfig(model=request.config.model, max_total_tokens=request.config.max_total_tokens,
                    request_max_output_tokens=request.config.request_max_output_tokens,
                    max_model_calls=min(100, request.config.max_model_calls), max_tool_steps=request.config.max_tool_steps,
                    max_seconds=request.config.agent_timeout, currency=request.config.currency,
                    max_cost=request.config.max_cost, max_run_cost=request.config.max_run_cost,
                    input_price=request.config.input_price, output_price=request.config.output_price,
                    cache_price=request.config.cache_price, price_source=request.config.price_source)
                meter = MeteredProvider(provider, limits, request.config.model, record_call, asyncio.Event())
                provider = meter
            async def emit(event: str, payload: dict) -> None:
                if event in {"provider_attempt_finished", "tool_step_finished", "run_finished", "run_paused"}:
                    atomic_write_json(output / "progress.json", store.run_ledger_snapshot())
            async def approve(call, _decision):
                # Host authorization for autonomous, local work in a disposable
                # container. Central permission hard-denials still take priority.
                if call.name == "Bash":
                    report = shell_policy_report(command=str(call.arguments.get("command", "")),
                        mode=PermissionMode.ACCEPT_EDITS, cwd=workspace, run_config=config)
                    return not (report.network or report.plan.external_path_write or report.plan.dangerous
                                or report.plan.sensitive_path_reference or report.plan.git_metadata_write)
                return call.name in {"Agent", "SendMessage", "TaskCreate", "TaskUpdate", "TaskStop", "EnterPlanMode", "ExitPlanMode"}
            async def review_plan(_payload):
                return PlanReviewResult(decision=PlanDecision.APPROVE_ACCEPT_EDITS)
            async def review_sandbox(_payload):
                return SandboxReviewDecision(approved=True)
            agent = CodingAgent(cwd=workspace, model=request.config.model, provider=provider, registry=registry,
                                session=store, permission_mode=PermissionMode.ACCEPT_EDITS, approve=approve, emit=emit,
                                review_plan=review_plan, review_sandbox=review_sandbox, run_config=config)
            run = await asyncio.wait_for(agent.run(prompt(request)), timeout=request.config.agent_timeout)
            result.status, result.stop_reason = "generated", run.stop_reason.value
            result.final_text, result.model_calls, result.tool_steps = run.final_text, run.model_calls, run.tool_steps
            result.usage = run.usage.to_dict()
            finished_run = True
            if result.stop_reason in {"error", "provider_retry_exhausted", "budget_measurement_unavailable", "needs_input", "blocked"}:
                result.status, result.error = "error", result.final_text
            elif result.stop_reason == "paused_time_budget":
                result.status, result.error = "timeout", result.final_text
            elif result.stop_reason == "cancelled":
                result.status, result.error = "interrupted", result.final_text
            if result.stop_reason in {"provider_retry_exhausted", "budget_measurement_unavailable"}:
                result.usage["usage_known"] = False
            if any(entry.type == "provider_attempt_finished" and entry.payload.get("status") != "success"
                   for entry in store.reader.logical_entries()):
                result.usage["usage_known"] = False
    except TimeoutError:
        result.status, result.error = "timeout", "Agent 超过每题运行时限。"
    except asyncio.CancelledError:
        result.status, result.error = "interrupted", "Agent 被中断。"
    except Exception as exc:
        # Provider exceptions may contain request metadata; scrub the selected key.
        result.error = str(exc)
        if provider is not None:
            secret = str(getattr(getattr(provider, "_client", None), "api_key", "") or secret)
        if secret:
            result.error = result.error.replace(secret, "[REDACTED]")
    finally:
        try:
            if agent is not None:
                await agent.agent_supervisor.pause_all()
            await ShellJobManager.for_session(store).stop_all()
        except Exception as exc:
            result.status, result.error = "error", f"运行进程清理失败：{exc}"
        if not finished_run and result.status in {"error", "timeout", "interrupted"}:
            snapshot = store.run_ledger_snapshot() or {}
            result.usage = {**snapshot.get("usage", {}), "usage_known": False}
            result.model_calls = snapshot.get("model_calls", 0)
            result.tool_steps = snapshot.get("tool_steps", 0)
        if meter is not None:
            # Ledger attempts can include budget denials without an HTTP request.
            # The meter counts actual calls and preserves unknown billed requests.
            result.model_calls = meter.calls
            result.usage.update(input_tokens=meter.input_tokens, output_tokens=meter.output_tokens,
                                cache_hit_tokens=meter.cache_tokens, usage_known=meter.usage_complete)
            result.reserved_cost_upper_bound = meter.reserved_cost
            if meter.stopped and meter.usage_complete:
                result.status, result.stop_reason = "generated", "paused_cost_budget"
                result.error = meter.stopped
        try:
            result.patch = collect_patch(workspace, baseline)
        except Exception as exc:
            result.status, result.error = "error", f"补丁导出失败：{exc}"
        if secret:
            result.error = result.error.replace(secret, "[REDACTED]")
            result.final_text = result.final_text.replace(secret, "[REDACTED]")
        result.duration_seconds = round(monotonic() - started, 3)
        entries = store.reader.logical_entries()
        counts: dict[str, int] = {}
        tools: dict[str, int] = {}
        last_test: dict = {}
        for entry in entries:
            counts[entry.type] = counts.get(entry.type, 0) + 1
            if entry.type == "tool_step_finished":
                name = entry.payload.get("name", "")
                tools[name] = tools.get(name, 0) + 1
            if entry.type == "shell_job_completed":
                command = entry.payload.get("command", "")
                if any(name in command for name in ("pytest", "unittest", "tox", "nosetests")):
                    last_test = {key: entry.payload.get(key) for key in ("command", "return_code", "status", "timed_out")}
        subagents = store.subagents.list_meta()
        result.behavior = {"event_counts": counts,
                           "tool_counts": tools, "tool_calls": sum(tools.values()),
                           "compact_triggered": bool(counts.get("compact_boundary")),
                           "subagent_count": len(subagents), "subagents": subagents,
                           "last_test": last_test,
                           "changed_files": sum(line.startswith("diff --git ") for line in result.patch.splitlines()),
                           "patch_lines": len(result.patch.splitlines()),
                           "sandbox_backend": config.shell_config.sandbox_backend,
                           "permission_mode": "accept_edits", "dangerous_bypass": False,
                           "public_web_access": False}
        (output / "patch.diff").write_text(result.patch)
        atomic_write_json(output / "generation.json", result.model_dump())
        store.close()
    return result


def recover_fatal_worker_error(request: WorkerRequest, output: Path, exc: Exception) -> GenerationResult:
    path = output / "generation.json"
    if path.exists():
        # A late session-close error must not erase an already durable patch,
        # request count and usage record.
        result = GenerationResult.model_validate_json(path.read_text())
        result.error = "\n".join(filter(None, (result.error, f"Worker finalization failed: {exc}")))
        return result
    setup_only = not (output / "provider-phase-started.json").exists()
    return GenerationResult(instance_id=request.task.instance_id, status="error", stop_reason="infrastructure_error",
        error=f"Worker {'setup' if setup_only else 'execution'} failed: {exc}", usage={"usage_known": setup_only},
        behavior={"infrastructure_error": True})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    request = WorkerRequest.model_validate_json(args.request.read_text())
    try:
        result = asyncio.run(run_worker(request, args.output))
    except Exception as exc:
        result = recover_fatal_worker_error(request, args.output, exc)
        atomic_write_json(args.output / "generation.json", result.model_dump())
    print(f"{result.instance_id}: {result.status} {result.stop_reason}", flush=True)
    if result.error:
        print(result.error, flush=True)
    raise SystemExit(0 if result.status in {"generated", "check"} else 1)


if __name__ == "__main__":
    main()

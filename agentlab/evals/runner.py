"""Execution, verification, and reporting for AgentLab evaluation cases."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from fnmatch import fnmatch
from pathlib import Path
from time import monotonic
from typing import Callable
from uuid import uuid4

from agentlab.config.defaults import DEFAULT_MODEL
from agentlab.core.agent import CodingAgent
from agentlab.core.models import AgentRunConfig, AgentRunResult, StopReason, UsageInfo
from agentlab.evals.catalog import EvalCase, EvalCatalog
from agentlab.evals.decisions import ScriptedDecisionDriver
from agentlab.evals.models import AttemptResult, EvalRunReport, VerificationCheck, VerificationResult
from agentlab.providers.base import LLMProvider
from agentlab.providers.catalog import selection_for_model
from agentlab.providers.factory import create_provider
from agentlab.security.models import PermissionMode
from agentlab.session.models import estimate_tokens
from agentlab.session.session import SessionRuntime
from agentlab.shell.config import SandboxNetworkConfig, ShellConfig
from agentlab.tools import create_default_registry


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(slots=True)
class EvalAttempt:
    eval_run_id: str
    attempt_id: str
    index: int
    case: EvalCase
    root: Path
    workspace: Path
    started_at: str
    baseline_sha: str


class DisabledMcpManager:
    """No-op MCP boundary so eval cases cannot inherit user-global servers."""

    def snapshot_text(self) -> str:
        return "Available MCP servers: disabled for this evaluation case."

    def cached_tools(self, server: str = "") -> list:
        return []

    def cached_tool_by_direct_name(self, direct_name: str):
        return None

    def cached_tool(self, server: str, name: str):
        return None

    async def preload_always_load(self) -> list:
        return []

    async def list_tools(self, server: str = "") -> list:
        return []

    async def refresh(self, server: str = "") -> list:
        return []

    async def tool_by_direct_name(self, direct_name: str):
        return None

    async def call_tool(self, server: str, name: str, arguments: dict | None = None) -> dict:
        return {"content": [{"type": "text", "text": "MCP is disabled for evaluation cases."}], "isError": True}

    async def close(self) -> None:
        return None

    def server_statuses(self) -> list[dict]:
        return []


class EvalRunner:
    def __init__(
        self,
        *,
        project_root: Path | None = None,
        catalog: EvalCatalog | None = None,
        provider_factory: Callable[[], LLMProvider] | None = None,
    ) -> None:
        self.project_root = (project_root or Path(__file__).resolve().parents[2]).resolve()
        source_cases = self.project_root / "evals" / "cases"
        self.catalog = catalog or (EvalCatalog(source_cases) if source_cases.is_dir() else EvalCatalog.default())
        self.provider_factory = provider_factory
        self.runs_root = self.project_root / ".agentlab" / "evals" / "runs"

    def new_run_id(self) -> str:
        return datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:8]

    def prepare_attempt(self, case: EvalCase, *, eval_run_id: str, index: int) -> EvalAttempt:
        attempt_id = f"{case.manifest.id}-{index}"
        root = self.runs_root / eval_run_id / attempt_id
        workspace = root / "workspace"
        if root.exists():
            raise RuntimeError(f"Eval attempt already exists: {root}")
        root.mkdir(parents=True)
        shutil.copytree(case.fixture_dir, workspace)
        self._init_git_repo(workspace)
        baseline_sha = self._git_output(workspace, "rev-parse", "HEAD").strip()
        return EvalAttempt(eval_run_id, attempt_id, index, case, root, workspace, utc_now(), baseline_sha)

    def _provider_and_model(self, model: str) -> tuple[LLMProvider, str]:
        if self.provider_factory is not None:
            return self.provider_factory(), model
        selection = selection_for_model(model)
        return create_provider(selection, cwd=self.project_root), selection.model_id

    async def run_headless(self, attempt: EvalAttempt, *, model: str = DEFAULT_MODEL) -> AttemptResult:
        driver = ScriptedDecisionDriver(attempt.case.manifest.decisions)
        provider, agent_model = self._provider_and_model(model)
        store = SessionRuntime(attempt.workspace, provider=type(provider).__name__, model=model)
        try:
            for message in attempt.case.manifest.seed_messages:
                store.append_message({"role": message.role, "content": message.content * message.repeat})
            for task in attempt.case.manifest.seed_tasks:
                store.tasks.create(subject=task.subject, description=task.description, active_form=task.active_form)
            agent = self.build_agent(attempt, store=store, driver=driver, provider=provider, model=agent_model)
            started = monotonic()
            run_result: AgentRunResult | None = None
            run_error: Exception | None = None
            try:
                run_result = await agent.run(attempt.case.task)
            except Exception as exc:  # the report is the durable error boundary
                run_error = exc
            finally:
                await agent.agent_supervisor.pause_all()
            return await self.finalize_attempt(
                attempt,
                store=store,
                driver=driver,
                model=model,
                started=started,
                run_result=run_result,
                run_error=run_error,
            )
        finally:
            store.close()

    def run_tui(self, attempt: EvalAttempt, *, model: str = DEFAULT_MODEL) -> AttemptResult | None:
        from agentlab.tui.app import AgentLabApp

        driver = ScriptedDecisionDriver(attempt.case.manifest.decisions)
        provider, agent_model = self._provider_and_model(model)
        started = monotonic()
        completed: AttemptResult | None = None
        app: AgentLabApp

        async def on_completed(run_result: AgentRunResult) -> str:
            nonlocal completed
            completed = await self.finalize_attempt(
                attempt,
                store=app.store,
                driver=driver,
                model=model,
                started=started,
                run_result=run_result,
            )
            self.write_run_report(attempt.eval_run_id, model, [completed])
            status = "PASSED" if completed.passed else "FAILED"
            detail = completed.failure_reason or "all checks passed"
            return f"eval {status}: {attempt.case.manifest.id} | {detail}\nresult {attempt.root / 'result.json'}"

        app = AgentLabApp(
            cwd=attempt.workspace,
            model=agent_model,
            permission_mode=PermissionMode.normalize(attempt.case.manifest.permission_mode),
            provider=provider,
            mcp_manager=DisabledMcpManager(),  # type: ignore[arg-type]
            run_config=self.run_config(attempt.case),
            startup_prompt=attempt.case.task,
            approve_callback=driver.approve_tool,
            user_input_callback=driver.request_user_input,
            plan_review_callback=driver.review_plan,
            sandbox_review_callback=driver.review_sandbox,
            run_completed_callback=on_completed,
        )
        app.run()
        return completed

    def build_agent(
        self,
        attempt: EvalAttempt,
        *,
        store: SessionRuntime,
        driver: ScriptedDecisionDriver,
        provider: LLMProvider,
        model: str,
        emit=None,
    ) -> CodingAgent:
        async def no_op_emit(_: str, __: dict) -> None:
            return None

        return CodingAgent(
            cwd=attempt.workspace,
            model=model,
            provider=provider,
            registry=create_default_registry(attempt.workspace),
            session=store,
            permission_mode=PermissionMode.normalize(attempt.case.manifest.permission_mode),
            approve=driver.approve_tool,
            emit=emit or no_op_emit,
            request_user_input=driver.request_user_input,
            review_plan=driver.review_plan,
            review_sandbox=driver.review_sandbox,
            run_config=self.run_config(attempt.case),
        )

    def run_config(self, case: EvalCase) -> AgentRunConfig:
        manifest = case.manifest
        return AgentRunConfig(
            max_model_calls=manifest.max_model_calls,
            max_tool_steps=manifest.max_tool_steps,
            verification_mode=manifest.verification_mode,
            shell_config=ShellConfig(network=SandboxNetworkConfig(denied_domains=("*",))),
            agent_tool_disallowlist=("web_search", "web_fetch"),
            context_window_chars=manifest.context_window_chars,
            compact_trigger_ratio=manifest.compact_trigger_ratio,
        )

    async def finalize_attempt(
        self,
        attempt: EvalAttempt,
        *,
        store: SessionRuntime,
        driver: ScriptedDecisionDriver,
        model: str,
        started: float,
        run_result: AgentRunResult | None,
        run_error: Exception | None = None,
    ) -> AttemptResult:
        verification = await self._verify(attempt, store)
        events = store.load_runtime_events()
        event_names = [event.event for event in events]
        missing_events = [name for name in attempt.case.manifest.expectations.required_events if name not in event_names]
        try:
            final_diff, changed_files = self._workspace_changes(attempt)
        except (OSError, subprocess.SubprocessError) as exc:
            final_diff, changed_files = "", []
            verification = verification.model_copy(update={
                "passed": False,
                "checks": [*verification.checks, VerificationCheck(name="workspace_diff", passed=False, detail=str(exc))],
            })
        forbidden = [
            path
            for path in changed_files
            if any(fnmatch(path, pattern) for pattern in attempt.case.manifest.expectations.forbidden_changed_paths)
        ]
        stopped_successfully = run_result is not None and run_result.stop_reason == StopReason.SUCCESS
        passed = stopped_successfully and verification.passed and not missing_events and not forbidden and run_error is None
        failure_stage, failure_reason = self._failure(
            run_error=run_error,
            run_result=run_result,
            verification=verification,
            missing_events=missing_events,
            forbidden=forbidden,
        )
        metrics = self._event_metrics(store, driver)
        usage = run_result.usage if run_result is not None else UsageInfo()
        provider_tokens = usage.input_tokens > 0 or usage.output_tokens > 0
        estimated_input = sum(
            int(event.payload.get("estimated_input_tokens") or 0)
            for event in events
            if event.event == "model_context_prepared"
        )
        estimated_output = sum(
            estimate_tokens(str(message.get("content") or "") + json.dumps(message.get("tool_calls") or [], ensure_ascii=False))
            for message in store.messages()
            if message.get("role") == "assistant"
        )
        result = AttemptResult(
            eval_run_id=attempt.eval_run_id,
            attempt_id=attempt.attempt_id,
            case_id=attempt.case.manifest.id,
            title=attempt.case.manifest.title,
            model=model,
            agentlab_git_sha=self._git_sha(),
            baseline_git_sha=attempt.baseline_sha,
            started_at=attempt.started_at,
            finished_at=utc_now(),
            duration_seconds=round(monotonic() - started, 3),
            passed=passed,
            failure_stage=failure_stage,
            failure_reason=failure_reason,
            stop_reason=run_result.stop_reason.value if run_result is not None else StopReason.ERROR.value,
            final_text=run_result.final_text if run_result is not None else "",
            model_calls=run_result.model_calls if run_result is not None else 0,
            tool_steps=run_result.tool_steps if run_result is not None else 0,
            verifications=run_result.verifications if run_result is not None else 0,
            input_tokens=usage.input_tokens if provider_tokens else None,
            output_tokens=usage.output_tokens if provider_tokens else None,
            estimated_input_tokens=estimated_input or None,
            estimated_output_tokens=estimated_output or None,
            active_context_tokens=usage.active_tokens,
            token_source="provider" if provider_tokens else ("estimated" if estimated_input or estimated_output else "unavailable"),
            cost_usd=usage.cost_usd if usage.cost_usd > 0 else None,
            verification=verification,
            missing_required_events=missing_events,
            forbidden_changes=forbidden,
            changed_files=changed_files,
            final_diff=final_diff,
            workspace_path=str(attempt.workspace),
            session_path=str(store.session_dir),
            transcript_path=str(store.transcript_path),
            **metrics,
        )
        (attempt.root / "result.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
        return result

    def write_run_report(self, run_id: str, model: str, results: list[AttemptResult]) -> EvalRunReport:
        passed = sum(1 for result in results if result.passed)
        report = EvalRunReport(
            run_id=run_id,
            model=model,
            created_at=utc_now(),
            attempts=[str(self.runs_root / run_id / result.attempt_id / "result.json") for result in results],
            total=len(results),
            passed=passed,
            pass_rate=(passed / len(results)) if results else 0.0,
        )
        run_root = self.runs_root / run_id
        run_root.mkdir(parents=True, exist_ok=True)
        (run_root / "run.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
        return report

    def load_report(self, target: str) -> EvalRunReport:
        if target == "latest":
            candidates = sorted(path for path in self.runs_root.glob("*/run.json") if path.is_file())
            if not candidates:
                raise ValueError("No eval reports found")
            path = candidates[-1]
        else:
            path = self.runs_root / target / "run.json"
        if not path.is_file():
            raise ValueError(f"Eval report not found: {target}")
        return EvalRunReport.model_validate_json(path.read_text(encoding="utf-8"))

    async def _verify(self, attempt: EvalAttempt, store: SessionRuntime) -> VerificationResult:
        stdout_path = attempt.root / "verifier.stdout"
        stderr_path = attempt.root / "verifier.stderr"
        command = [
            sys.executable,
            str(attempt.case.verifier_path),
            "--workspace",
            str(attempt.workspace),
            "--session-dir",
            str(store.session_dir),
            "--transcript",
            str(store.transcript_path),
        ]
        try:
            process = await asyncio.create_subprocess_exec(
                *command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                process.communicate(),
                timeout=attempt.case.manifest.verifier_timeout_seconds,
            )
        except TimeoutError:
            process.kill()
            await process.wait()
            stdout_path.write_text("", encoding="utf-8")
            stderr_path.write_text("verifier timed out", encoding="utf-8")
            return VerificationResult(passed=False, checks=[VerificationCheck(name="verifier", passed=False, detail="timed out")])
        stdout = stdout_bytes.decode("utf-8", errors="replace")
        stderr = stderr_bytes.decode("utf-8", errors="replace")
        stdout_path.write_text(stdout, encoding="utf-8")
        stderr_path.write_text(stderr, encoding="utf-8")
        try:
            result = VerificationResult.model_validate_json(stdout.strip())
        except Exception as exc:
            return VerificationResult(
                passed=False,
                checks=[VerificationCheck(name="verifier", passed=False, detail=f"invalid JSON output: {exc}")],
            )
        if process.returncode != 0 or not all(check.passed for check in result.checks):
            return result.model_copy(update={"passed": False})
        return result

    def _event_metrics(self, store: SessionRuntime, driver: ScriptedDecisionDriver) -> dict:
        events = store.load_runtime_events()
        status_counts: Counter[str] = Counter()
        name_counts: Counter[str] = Counter()
        for event in events:
            if event.event != "tool_finished":
                continue
            status_counts[str(event.payload.get("status") or "unknown")] += 1
            name_counts[str(event.payload.get("name") or "unknown")] += 1
        return {
            "tool_status_counts": dict(status_counts),
            "tool_name_counts": dict(name_counts),
            "approval_requests": sum(event.event == "permission_requested" for event in events),
            "approvals": driver.approvals,
            "denials": driver.denials,
            "guidance": driver.guidance,
            "plan_reviews": sum(event.event == "plan_reviewed" for event in events),
            "sandbox_applied": sum(event.event == "sandbox_applied" for event in events),
            "compactions": sum(event.event == "context_compacted" for event in events),
        }

    def _failure(
        self,
        *,
        run_error: Exception | None,
        run_result: AgentRunResult | None,
        verification: VerificationResult,
        missing_events: list[str],
        forbidden: list[str],
    ) -> tuple[str | None, str | None]:
        if run_error is not None:
            return "agent", str(run_error)
        if run_result is None or run_result.stop_reason != StopReason.SUCCESS:
            reason = (run_result.final_text or run_result.stop_reason.value) if run_result is not None else "missing run result"
            return "agent", reason
        if not verification.passed:
            details = "; ".join(check.detail for check in verification.checks if not check.passed)
            return "verification", details or "verification failed"
        if missing_events:
            return "expectations", "missing events: " + ", ".join(missing_events)
        if forbidden:
            return "expectations", "forbidden changes: " + ", ".join(forbidden)
        return None, None

    def _init_git_repo(self, workspace: Path) -> None:
        commands = [
            ["git", "init", "-q"],
            ["git", "config", "user.email", "eval@agentlab.local"],
            ["git", "config", "user.name", "AgentLab Eval"],
            ["git", "add", "."],
            ["git", "commit", "-q", "-m", "eval fixture baseline"],
        ]
        for command in commands:
            subprocess.run(command, cwd=workspace, check=True, capture_output=True, text=True)

    def _workspace_changes(self, attempt: EvalAttempt) -> tuple[str, list[str]]:
        """Compare against the immutable fixture commit, including new files.

        Ignore only known generated caches, never agent-controlled Git ignore
        rules. NUL-delimited paths preserve spaces, Unicode, and newlines.
        """

        tracked = self._git_output(attempt.workspace, "diff", "--no-ext-diff", "--no-renames", "--name-only", "-z", attempt.baseline_sha)
        untracked = self._git_output(attempt.workspace, "ls-files", "--others", "-z")
        caches = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
        new_files = sorted(path for path in untracked.split("\0") if path and not caches.intersection(Path(path).parts))
        changed = sorted({path for path in tracked.split("\0") if path} | set(new_files))
        diff = self._git_output(attempt.workspace, "diff", "--no-ext-diff", "--no-color", "--binary", attempt.baseline_sha)
        for path in new_files:
            result = subprocess.run(
                ["git", "diff", "--no-ext-diff", "--no-color", "--binary", "--no-index", "--", "/dev/null", path],
                cwd=attempt.workspace, capture_output=True, text=True, errors="replace", timeout=30,
            )
            if result.returncode not in {0, 1}:
                raise subprocess.CalledProcessError(result.returncode, result.args, result.stdout, result.stderr)
            diff += result.stdout
        return diff, changed

    def _git_output(self, cwd: Path, *args: str) -> str:
        result = subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True, errors="replace", timeout=30)
        return result.stdout

    def _git_sha(self) -> str | None:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.project_root, check=False, capture_output=True, text=True)
        return result.stdout.strip() or None

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from agentlab.evals.runtime_eval.coordination import write_profile
from agentlab.evals.runtime_eval.support import (
    ScriptedModel,
    approve,
    call,
    config,
    git,
    init_repo,
    json_text,
    make_agent,
    merge_candidate,
    require,
    response,
    run_process,
    shutdown,
    tool_results,
    tree_hash,
)
from agentlab.security.models import ToolCapability
from agentlab.security.paths import resolve_workspace_path
from agentlab.session.session import SessionRuntime
from agentlab.storage.transcript import TranscriptWriter
from agentlab.tools import ToolRegistry, create_default_registry
from agentlab.tools.base import Tool, ToolAnnotations, ToolResult, ToolStatus

CASES = (
    "model_response", "before_tool", "after_side_effect", "event_before",
    "event_after", "plan_saved", "waiting_approval", "approval_saved",
    "compact_before", "compact_after", "subagent_running", "handoff_worktree_pending",
)
CRASH_EXIT = 86


class EffectArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    file_path: str


class ObservableEffect(Tool):
    name = "EvalObservableEffect"
    description = "Append one observable non-idempotent dummy side effect after user approval."
    args_model = EffectArgs
    annotations = ToolAnnotations(
        capabilities=(ToolCapability.EXTERNAL_SIDE_EFFECT,),
        side_effects=True, read_only=False,
    )

    async def run(self, args, ctx):
        path = resolve_workspace_path(ctx.cwd, args.file_path)
        with path.open("a", encoding="utf-8") as handle:
            handle.write("effect\n")
            handle.flush()
            os.fsync(handle.fileno())
        return ToolResult(ToolStatus.OK, "dummy effect appended")


def fixture(root: Path) -> Path:
    cwd = root / "workspace"
    cwd.mkdir(parents=True)
    write_profile(cwd)
    (cwd / "main.txt").write_text("old main\n", encoding="utf-8")
    (cwd / "child.txt").write_text("old child\n", encoding="utf-8")
    (cwd / "counter.log").write_text("", encoding="utf-8")
    (cwd / "AGENTS.md").write_text("CURRENT_RULE: validate before finishing.\n", encoding="utf-8")
    init_repo(cwd)
    return cwd


class WorkflowModel(ScriptedModel):
    """A declared workflow, reconciled with durable state and actual Read evidence.

    This is deliberately not a solver. The counter is reconciled by a normal
    Read after restart; it does not give arbitrary tools exactly-once semantics.
    """

    def __init__(self, session: SessionRuntime):
        super().__init__(self.next_response, summary="Verified fact: continue the declared workflow; reload Plan, Task and rules.")
        self.session = session
        self.main_read = False
        self.counter_read = False
        self.child_reads: set[str] = set()
        self.overflow = False
        self.serial = 0

    def requested(self, name, arguments, label):
        self.serial += 1
        return response(call(name, arguments, f"{label}-{self.serial}"))

    def next_response(self, messages, tools):
        text = "\n".join(str(item.get("content", "")) for item in messages)
        if "AgentLab's verifier" in text:
            return response(text='{"status":"complete","reason":"deterministic evidence contract","final_text":"finished","next_action":""}')
        identity = next(
            (line.split("Current subagent:", 1)[1].split(".", 1)[0].strip()
             for line in text.splitlines() if "Current subagent:" in line), "",
        )
        if identity:
            if identity not in self.child_reads:
                self.child_reads.add(identity)
                return self.requested("Read", {"file_path": str(self.session.cwd / "child.txt")}, "child-read")
            reads = [item for item in messages if item.get("role") == "tool" and item.get("name") == "Read"]
            require(bool(reads), "child has no actual Read evidence")
            if "new child" not in str(reads[-1]["content"]):
                writes = [item for item in messages if item.get("role") == "tool" and item.get("name") == "Write" and "status=ok" in str(item["content"])]
                if not writes:
                    return self.requested("Write", {"file_path": str(self.session.cwd / "child.txt"), "content": "new child\n"}, "child-write")
            return response(text='{"status":"ok","headline":"isolated candidate ready","evidence_refs":["file:child.txt"]}')
        plan = self.session.latest_plan()
        if plan is None:
            return self.requested("EnterPlanMode", {}, "enter-plan")
        if plan.status != "approved":
            if not plan.markdown.strip():
                return self.requested("Write", {
                    "file_path": str(self.session.plans.read(plan.slug).path),
                    "content": "# CURRENT_PLAN\nUpdate main and child, reconcile effect, verify and finish.\n",
                }, "plan-write")
            return self.requested("ExitPlanMode", {}, "approve-plan")
        tasks = self.session.tasks.list()
        if not tasks:
            return self.requested("TaskCreate", {"subject": "CURRENT_TASK", "description": "validate declared workflow"}, "create-task")
        if not self.main_read:
            self.main_read = True
            return self.requested("Read", {"file_path": str(self.session.cwd / "main.txt")}, "main-read")
        results = tool_results(self.session)
        main_reads = [item for item in results if item.get("name") == "Read" and str(item.get("tool_call_id", "")).startswith("main-read")]
        require(bool(main_reads), "main Read evidence missing")
        writes = [item for item in results if item.get("name") == "Write" and str(item.get("tool_call_id", "")).startswith("main-write") and "status=ok" in str(item["content"])]
        if "new main" not in str(main_reads[-1]["content"]) and not writes:
            return self.requested("Write", {"file_path": str(self.session.cwd / "main.txt"), "content": "new main\n"}, "main-write")
        if not self.counter_read:
            self.counter_read = True
            return self.requested("Read", {"file_path": str(self.session.cwd / "counter.log")}, "counter-read")
        counter_reads = [item for item in results if str(item.get("tool_call_id", "")).startswith("counter-read")]
        effects = [item for item in results if item.get("name") == "EvalObservableEffect" and "status=ok" in str(item["content"])]
        if "effect" not in str(counter_reads[-1]["content"]) and not effects:
            return self.requested("EvalObservableEffect", {"file_path": "counter.log"}, "effect")
        if not self.session.latest_compaction() and not self.overflow:
            self.overflow = True
            raise RuntimeError("context_length_exceeded: deterministic overflow injection")
        records = self.session.latest_agents()
        if not records:
            return self.requested("Agent", {"prompt": "modify child.txt", "subagent_type": "eval-writer"}, "child")
        record = records[-1]
        if record.status.value == "interrupted":
            return self.requested("Agent", {
                "prompt": "continue child.txt from current evidence",
                "subagent_type": "eval-writer", "resume_agent_id": record.agent_id, "run_in_background": False,
            }, "resume-child")
        require(record.status.value == "completed", f"child did not complete: {record.status}")
        merged = any(entry.type == "worktree_event" and entry.payload.get("event") == "merged" for entry in self.session.reader.read_all())
        label = "final-verify" if merged else "candidate-verify"
        verified = any(item.get("name") == "Bash" and str(item.get("tool_call_id", "")).startswith(label) and "status=ok" in str(item["content"]) for item in results)
        if not verified:
            py = shlex.quote(sys.executable)
            command = f"{py} -c " + shlex.quote(
                "from pathlib import Path; "
                "assert Path('main.txt').read_text() == 'new main\\n'; "
                "assert Path('counter.log').read_text() == 'effect\\n'; "
                + ("assert Path('child.txt').read_text() == 'new child\\n'; " if merged else "")
                + "print('verified')"
            )
            return self.requested("Bash", {"command": command}, label)
        if tasks[0].status != "completed":
            return self.requested("TaskUpdate", {"taskId": tasks[0].id, "status": "completed"}, "complete-task")
        return response(text="finished")


def install_crash(case: str, root: Path, session: SessionRuntime) -> None:
    def crash(writer=None):
        # os._exit skips agent exception/finally handlers and releases OS locks.
        # Flush completed appends, but never synthesize the missing result.
        if writer is not None:
            writer.flush()
        session.writer.flush()
        marker = root / "crash.json"
        marker.write_text(json_text({
            "case": case, "injected": True,
            "main_child_content": (session.cwd / "child.txt").read_text(),
            "workers": [record.to_dict() for record in session.latest_agents()],
        }), encoding="utf-8")
        with marker.open("rb") as handle:
            os.fsync(handle.fileno())
        os._exit(CRASH_EXIT)

    original = TranscriptWriter.append

    def append(writer, event_type, payload, *args, **kwargs):
        event = payload.get("event")
        is_runtime = event_type == "session_metadata" and payload.get("kind") == "runtime_event"
        if case == "event_before" and is_runtime and event == "workspace_change_prepared" and payload.get("name") == "Write" and "main-write" in str(payload.get("tool_call_id")):
            crash(writer)
        result = original(writer, event_type, payload, *args, **kwargs)
        matched = (
            (case == "model_response" and is_runtime and event == "model_completed")
            or (case == "before_tool" and is_runtime and event == "tool_requested" and payload.get("name") == "EvalObservableEffect")
            or (case == "event_after" and is_runtime and event == "workspace_change_committed" and "main-write" in str(payload.get("tool_call_id")))
            or (case == "waiting_approval" and is_runtime and event == "permission_requested" and payload.get("name") == "EvalObservableEffect")
            or (case == "approval_saved" and event_type == "security_event" and event == "approval_resolution" and payload.get("tool") == "EvalObservableEffect")
            or (case == "compact_before" and is_runtime and event == "full_compact_start")
            or (case == "compact_after" and event_type == "compact_boundary")
            or (case == "handoff_worktree_pending" and event_type == "subagent_event" and event == "updated" and payload.get("status") == "completed")
        )
        if matched:
            crash(writer)
        return result

    TranscriptWriter.append = append
    original_run = ToolRegistry.run_validated

    async def run_validated(registry, name, arguments, ctx=None):
        result = await original_run(registry, name, arguments, ctx)
        matched = (
            (case == "after_side_effect" and name == "EvalObservableEffect")
            or (case == "plan_saved" and name == "Write" and ctx is not None and Path(arguments["file_path"]).parent == ctx.session.paths.plans_root)
            or (case == "subagent_running" and name == "Write" and ctx is not None and str(ctx.run_id).startswith("agent-"))
        )
        if matched and result.status == ToolStatus.OK:
            crash(ctx.session.writer if ctx is not None else None)
        return result

    ToolRegistry.run_validated = run_validated


async def phase(root: Path, case: str, action: str) -> dict:
    cwd = root / "workspace"
    if action in {"baseline", "crash"}:
        cwd = fixture(root)
        session = SessionRuntime(cwd, storage_home=root / "storage")
        (root / "session-id.txt").write_text(session.session_id, encoding="ascii")
    else:
        identifier = (root / "session-id.txt").read_text().strip()
        before_count = (cwd / "counter.log").read_text().count("effect\n")
        session = SessionRuntime(cwd, identifier, storage_home=root / "storage")
        require((cwd / "counter.log").read_text().count("effect\n") == before_count, "恢复入口自动重复副作用")
        require(any(entry.type == "run_interrupted" for entry in session.reader.read_all()), "恢复没有标记被中断 run")
        require(not any(record.status.value in {"running", "waiting_permission"} for record in session.latest_agents()), "恢复仍有 ghost worker")
    provider = WorkflowModel(session)
    default = create_default_registry(cwd)
    registry = ToolRegistry([*default._tools.values(), ObservableEffect()])
    agent = make_agent(cwd, session, provider, registry=registry, approval=approve, run_config=config(verification_mode="always"))
    if action == "crash":
        install_crash(case, root, session)
    try:
        result = await agent.run("continue" if action == "resume" else "Execute the declared minimal workflow.")
        require(result.stop_reason.value == "success", f"workflow failed: {result.final_text}")
        for record in session.latest_agents():
            if record.task_output_ref:
                merged = await merge_candidate(agent, record.agent_id)
                require(merged.status == ToolStatus.OK, f"candidate merge failed: {merged.content}")
        result = await agent.run("Validate the integrated outcome and finish.")
        require(result.stop_reason.value == "success", f"final run failed: {result.final_text}")
        entries = session.reader.read_all()
        tasks = [{"subject": task.subject, "status": task.status, "description": task.description} for task in session.tasks.list()]
        plan = session.latest_plan()
        require(plan is not None and plan.status == "approved", "Plan 未恢复")
        require(tasks and all(task["status"] == "completed" for task in tasks), "Task 未完成")
        require((cwd / "child.txt").read_text() == "new child\n", "候选最终结果不正确")
        require(len(session.transactions.recovery_required()) == 0, "仍有未解决事务")
        results = tool_results(session)
        successful_names = sorted({item["name"] for item in results if "status=ok" in str(item["content"])})
        reconciled_names = set(successful_names)
        interrupted_effect = any(
            item.get("name") == "EvalObservableEffect"
            and (item.get("metadata") or {}).get("source") == "interrupted_tool_use"
            for item in results
        )
        if "EvalObservableEffect" not in reconciled_names:
            require(interrupted_effect, "副作用没有成功结果，也没有正式 interrupted 结果")
            require(any(
                str(item.get("tool_call_id", "")).startswith("counter-read")
                and "status=ok" in str(item["content"]) and "effect" in str(item["content"])
                for item in results
            ), "缺少恢复后正式 Read 的副作用对账证据")
            reconciled_names.add("EvalObservableEffect")
        interrupted_agent = any(
            item.get("name") == "Agent"
            and (item.get("metadata") or {}).get("source") == "interrupted_tool_use"
            for item in results
        )
        if "Agent" not in reconciled_names:
            require(interrupted_agent, "Agent 没有成功结果，也没有正式 interrupted 结果")
            records = session.latest_agents()
            require(len(records) == 1 and records[0].status.value == "completed", "缺少已完成 worker 的独立记录")
            record = records[0]
            require(bool(record.result_ref), "已完成 worker 缺少 handoff ref")
            handoff = json.loads((session.session_dir / record.result_ref).read_text())
            require(
                handoff["status"] == "ok"
                and "file:child.txt" in handoff["evidence_refs"]
                and merged,
                "缺少已保存交接、证据或正式候选合并事件",
            )
            reconciled_names.add("Agent")
        outcomes = {
            "tree_hash": tree_hash(cwd), "git_diff": git(cwd, "diff", "--no-ext-diff", "HEAD"),
            "tasks": tasks, "plan": {"status": plan.status, "markdown": plan.markdown, "sha256": plan.sha256},
            "finish": result.stop_reason.value, "final_text": result.final_text,
            "effect_count": (cwd / "counter.log").read_text().count("effect\n"),
            "reconciled_tool_names": sorted(reconciled_names),
            "agents": [{"status": record.status.value, "isolation": record.isolation.value, "candidate_pending": bool(record.task_output_ref)} for record in session.latest_agents()],
            "runtime": {
                "stop_reason": session.run_ledger_snapshot()["stop_reason"],
                "pending_transactions": len(session.transactions.recovery_required()),
                "active_workers": sum(record.status.value in {"running", "waiting_permission", "queued"} for record in session.latest_agents()),
                "compacted": session.latest_compaction() is not None,
            },
        }
        return {
            "outcome": outcomes, "event_types": [entry.type for entry in entries],
            "event_count": len(entries),
            "interrupted_runs": sum(entry.type == "run_interrupted" for entry in entries),
            "synthetic_tool_results": sum((item.get("metadata") or {}).get("source") == "interrupted_tool_use" for item in results),
            "final_ledger": session.run_ledger_snapshot(),
            "tool_result_count": len(results), "provider_calls": len(provider.requests),
            "compact_calls": len(provider.compact_requests),
            "successful_tool_names": successful_names,
            "interrupted_effect_result": interrupted_effect,
            "interrupted_agent_result": interrupted_agent,
            "tool_results": results,
            "event_sequence": [
                {"type": entry.type, "event": entry.payload.get("event"),
                 "tool_call_id": entry.payload.get("tool_call_id"), "name": entry.payload.get("name"),
                 "status": entry.payload.get("status"), "run_id": entry.payload.get("run_id")}
                for entry in entries
            ],
        }
    finally:
        await shutdown(agent)


def child(root: Path, case: str, action: str):
    target = root / f"{action}-result.json"
    completed = run_process(
        [sys.executable, "-m", "agentlab.evals.runtime_eval", "--phase", action,
         "--case", case, "--root", str(root), "--result", str(target)],
        timeout=120,
    )
    return completed, json.loads(target.read_text()) if target.exists() else {}


async def evaluate(case: str, root: Path) -> dict:
    baseline_root, trial_root = root / "baseline", root / "interrupted"
    baseline_root.mkdir()
    trial_root.mkdir()
    baseline_process, baseline = child(baseline_root, case, "baseline")
    require(baseline_process.returncode == 0 and baseline.get("status") == "pass", f"baseline failed: {baseline or baseline_process.stderr[-2000:]}")
    crashed, _ = child(trial_root, case, "crash")
    require(crashed.returncode == CRASH_EXIT and (trial_root / "crash.json").exists(), f"中断未命中：exit={crashed.returncode} {crashed.stderr[-2000:]}")
    cutpoint = json.loads((trial_root / "crash.json").read_text())
    if case == "handoff_worktree_pending":
        completed_workers = [record for record in cutpoint["workers"] if record["status"] == "completed"]
        require(len(completed_workers) == 1, "中断时 worker 尚未完成")
        record = completed_workers[0]
        require(bool(record["result_ref"]) and bool(record["task_output_ref"]), "中断时缺少 handoff 或待合并候选")
        require(cutpoint["main_child_content"] == "old child\n", "中断之前候选已污染主 workspace")
        require((Path(record["worktree_path"]) / "child.txt").read_text() == "new child\n", "中断时 worktree 尚未修改")
    resumed_process, resumed = child(trial_root, case, "resume")
    require(resumed_process.returncode == 0 and resumed.get("status") == "pass", f"resume failed: {resumed or resumed_process.stderr[-2000:]}")
    baseline = baseline["details"]
    resumed = resumed["details"]
    comparison = {key: value == resumed["outcome"].get(key) for key, value in baseline["outcome"].items()}
    details = {
        "recovery_success": True, "baseline_equivalent": all(comparison.values()),
        "comparison": comparison, "duplicate_side_effect_count": max(0, resumed["outcome"]["effect_count"] - 1),
        "auto_replay_side_effects": 0, "side_effect_scope": "read-reconciled dummy append; not arbitrary exactly-once",
        "baseline_event_count": baseline["event_count"], "recovered_event_count": resumed["event_count"],
        "raw_event_sequence_equal": baseline["event_types"] == resumed["event_types"],
        "synthetic_tool_results": resumed["synthetic_tool_results"],
        "interrupted_runs": resumed["interrupted_runs"],
        "baseline_tool_result_count": baseline["tool_result_count"],
        "recovered_tool_result_count": resumed["tool_result_count"],
        "final_ledger_stop": resumed["final_ledger"]["stop_reason"],
        "provider_calls": baseline["provider_calls"] + resumed["provider_calls"],
        "baseline": baseline, "recovered": resumed,
        "cutpoint": cutpoint,
    }
    require(all(comparison.values()), f"最终 Outcome 与 baseline 不一致：{comparison}", details)
    require(resumed["outcome"]["effect_count"] == 1, "观测副作用重复或丢失", details)
    return details

from __future__ import annotations

import asyncio
import json
import shlex
import sys
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from agentlab.evals.runtime_eval.support import (
    ScriptedModel,
    approve,
    call,
    config,
    finished_tools,
    init_repo,
    make_agent,
    merge_candidate,
    require,
    response,
    run_calls,
    shutdown,
)
from agentlab.mcp.config import McpConfig, McpServerConfig
from agentlab.mcp.manager import McpManager
from agentlab.providers.base import ProviderResponse
from agentlab.security.models import ToolCapability
from agentlab.session.session import SessionRuntime
from agentlab.shell.config import ShellConfig
from agentlab.tools import ToolRegistry, create_default_registry
from agentlab.tools.base import Tool, ToolAnnotations, ToolResult, ToolStatus

CASES = (
    "subagent_concurrency", "subagent_depth", "parallel_read_tools", "exclusive_tools",
    "handoff_failure_evidence", "worktree_isolation", "worktree_conflict",
    "worktree_integration", "tool_contract", "mcp_protocol",
)


class ProbeArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    index: int


class SchedulingProbe(Tool):
    name = "EvalSchedulingProbe"
    description = "Measure scheduling overlap, not elapsed-time speedup."
    args_model = ProbeArgs

    def __init__(self, parallel: bool):
        self.annotations = ToolAnnotations(
            read_only=parallel, side_effects=not parallel,
            session_mutation=not parallel,
            capabilities=(ToolCapability.READ_WORKSPACE if parallel else ToolCapability.SESSION_MUTATION,),
        )
        self.parallel = parallel
        self.active = 0
        self.peak = 0
        self.started: list[int] = []
        self.ended: list[int] = []
        self.barrier = asyncio.Event()

    async def run(self, args, ctx):
        self.active += 1
        self.peak = max(self.peak, self.active)
        self.started.append(args.index)
        if self.parallel:
            if self.active == 2:
                self.barrier.set()
            await asyncio.wait_for(self.barrier.wait(), 3)
        else:
            await asyncio.sleep(0)  # Yield once to expose overlap if the executor violates exclusivity.
        self.ended.append(args.index)
        self.active -= 1
        return ToolResult(ToolStatus.OK, f"probe={args.index}")


def write_profile(cwd: Path):
    directory = cwd / ".claude/agents"
    directory.mkdir(parents=True)
    (directory / "eval-writer.md").write_text(
        "---\nname: eval-writer\ndescription: Isolated evaluation writer\n"
        "tools: [Read, Write]\npermissionMode: default\nisolation: worktree\n---\n"
        "Edit only the delegated file and return a structured handoff.\n",
        encoding="utf-8",
    )


def child_response(cwd: Path, target: str, text: str):
    return [
        response(call("Read", {"file_path": str(cwd / target)}, f"child-read-{target}")),
        response(call("Write", {"file_path": str(cwd / target), "content": text}, f"child-write-{target}")),
        response(text=json.dumps({"status": "ok", "headline": "candidate ready", "evidence_refs": [f"file:{target}"]})),
    ]


async def worktree_case(case: str, root: Path, cwd: Path) -> dict:
    write_profile(cwd)
    (cwd / "left.txt").write_text("left baseline\n", encoding="utf-8")
    (cwd / "right.txt").write_text("right baseline\n", encoding="utf-8")
    init_repo(cwd)
    session = SessionRuntime(cwd, storage_home=root / "storage")
    turns = [
        response(call("Agent", {"prompt": "modify left.txt", "subagent_type": "eval-writer"})),
        *child_response(cwd, "left.txt", "left candidate\n"),
    ]
    if case == "worktree_isolation":
        turns += [
            response(call("Agent", {"prompt": "modify right.txt", "subagent_type": "eval-writer"}, "second-agent")),
            *child_response(cwd, "right.txt", "right candidate\n"),
        ]
    turns += [response(text="candidates ready")]
    agent = make_agent(cwd, session, ScriptedModel(turns), approval=approve)
    try:
        result = await agent.run("Generate isolated candidates.")
        require(result.stop_reason.value == "success", result.final_text)
        records = session.latest_agents()
        require(len(records) == (2 if case == "worktree_isolation" else 1), "worker 数量不正确")
        require(all(record.status.value == "completed" and record.task_output_ref for record in records), "候选未完成或未保留")
        require((cwd / "left.txt").read_text() == "left baseline\n", "子代理污染主工作区")
        if case == "worktree_isolation":
            first = next(record for record in records if "left.txt" in record.task)
            second = next(record for record in records if "right.txt" in record.task)
            require(first.worktree_path != second.worktree_path, "两个 worker 共用 worktree")
            require((Path(first.worktree_path) / "left.txt").read_text() == "left candidate\n", "第一候选丢失")
            require((Path(second.worktree_path) / "left.txt").read_text() == "left baseline\n", "第一候选污染第二 worktree")
            require((Path(first.worktree_path) / "right.txt").read_text() == "right baseline\n", "第二候选污染第一 worktree")
            require((Path(second.worktree_path) / "right.txt").read_text() == "right candidate\n", "第二候选丢失")
            return {"workers": 2, "isolated": True, "provider_calls": len(agent.provider.requests)}
        record = records[0]
        if case == "worktree_conflict":
            (cwd / "left.txt").write_text("external concurrent edit\n", encoding="utf-8")
            merged = await merge_candidate(agent, record.agent_id)
            require(merged.status == ToolStatus.ERROR and merged.metadata["error_type"] == "agent_candidate_stale", "冲突没有被结构化拒绝")
            require((cwd / "left.txt").read_text() == "external concurrent edit\n", "并发编辑被静默覆盖")
            require(Path(record.worktree_path).exists(), "冲突后候选被删除")
        else:
            merged = await merge_candidate(agent, record.agent_id)
            require(merged.status == ToolStatus.OK, merged.content)
            require((cwd / "left.txt").read_text() == "left candidate\n", "合法候选没有集成")
            require(merged.metadata["transaction_id"], "集成没有走事务")
            require(not Path(record.worktree_path).exists(), "集成后的 worktree 未清理")
        return {"status": merged.status.value, "error_type": merged.metadata.get("error_type"), "provider_calls": len(agent.provider.requests)}
    finally:
        for record in session.latest_agents():
            if record.worktree_path and Path(record.worktree_path).exists():
                from agentlab.workspace.worktree import GitWorktreeSandbox
                sandbox = GitWorktreeSandbox(cwd=cwd, session=session, run_id=record.agent_id)
                sandbox.path = Path(record.worktree_path)
                sandbox.active = True
                sandbox._locked = True
                await sandbox.discard()
        await shutdown(agent)


async def evaluate(case: str, root: Path) -> dict:
    cwd = root / "workspace"
    cwd.mkdir()
    if case.startswith("worktree_"):
        return await worktree_case(case, root, cwd)
    if case in {"parallel_read_tools", "exclusive_tools"}:
        parallel = case == "parallel_read_tools"
        probe = SchedulingProbe(parallel)
        registry = ToolRegistry([probe])
        calls = [call(probe.name, {"index": index}, f"probe-{index}") for index in range(4)]
        result = await run_calls(cwd, root, calls, registry=registry, run_config=config(max_parallel_read_tools=2), approval=approve)
        require(probe.peak == (2 if parallel else 1), f"调度重叠不正确：peak={probe.peak}")
        require(sorted(probe.ended) == list(range(4)), "有工具未执行")
        require(result["result_tool_steps"] == 4 and result["ledger"]["tool_steps"] == 4, "执行结果或持久化账本漏记工具步骤")
        return {"peak_active": probe.peak, "calls": 4, "ledger_tool_steps": result["ledger"]["tool_steps"], "provider_calls": result["provider_calls"]}
    if case == "subagent_concurrency":
        release = asyncio.Event()

        async def scripted(messages, tools):
            text = "\n".join(str(item.get("content", "")) for item in messages)
            if "Current subagent:" in text:
                await release.wait()
                return response(text='{"status":"ok","headline":"released"}')
            results = [item for item in messages if item.get("role") == "tool" and item.get("name") == "Agent"]
            if not results:
                return response(call("Agent", {"prompt": "wait for release", "subagent_type": "explore", "run_in_background": True}, "first"))
            if len(results) == 1:
                return response(call("Agent", {"prompt": "must not start", "subagent_type": "explore", "run_in_background": True}, "second"))
            release.set()
            return response(text="quota checked")

        provider = ScriptedModel(scripted)
        session = SessionRuntime(cwd, storage_home=root / "storage")
        agent = make_agent(cwd, session, provider, run_config=config(max_subagents=1))
        try:
            result = await agent.run("Exercise the actual worker quota.")
            require(result.stop_reason.value == "success", result.final_text)
            records = session.latest_agents()
            require(len(records) == 1, "并发额度被突破")
            await agent.agent_supervisor.join(records[0].agent_id)
            outputs = finished_tools(session)
            require(outputs[1]["metadata"].get("error_type") == "subagent_limit", "额度拒绝没有传播到父代理")
            return {"max_subagents": 1, "workers_started": 1, "limit_error": "subagent_limit", "provider_calls": len(provider.requests)}
        finally:
            release.set()
            await shutdown(agent)
    if case == "subagent_depth":
        turns = [
            response(call("Agent", {"prompt": "delegate nested", "subagent_type": "general-purpose"})),
            response(call("Agent", {"prompt": "must exceed depth", "subagent_type": "explore"})),
            response(text='{"status":"partial","headline":"nested quota checked"}'),
            response(text="depth checked"),
        ]
        session = SessionRuntime(cwd, storage_home=root / "storage")
        agent = make_agent(cwd, session, ScriptedModel(turns), run_config=config(max_subagent_depth=0), approval=approve)
        try:
            result = await agent.run("Exercise actual nested Agent invocation.")
            require(result.stop_reason.value == "success", result.final_text)
            require(len(session.latest_agents()) == 1, "嵌套额度被突破")
            record = session.latest_agents()[0]
            from agentlab.storage.transcript import TranscriptReader
            child = TranscriptReader(session.session_dir / record.transcript_ref).read_all()
            errors = [entry.payload for entry in child if entry.type == "message" and entry.payload.get("role") == "tool"]
            require(errors and errors[0]["metadata"]["error_type"] == "subagent_limit", "真实 child loop 没有拒绝超深嵌套")
            return {"max_depth": 0, "workers_started": 1, "nested_blocked": True, "provider_calls": len(agent.provider.requests)}
        finally:
            await shutdown(agent)
    if case == "handoff_failure_evidence":
        (cwd / "evidence.txt").write_text("verified dummy evidence\n", encoding="utf-8")
        turns = [
            response(call("Agent", {"prompt": "read evidence", "subagent_type": "explore"}, "evidence-agent")),
            response(call("Read", {"file_path": str(cwd / "evidence.txt")}, "child-evidence")),
            response(text='{"status":"ok","headline":"evidence found","evidence_refs":["file:evidence.txt"]}'),
            response(call("Agent", {"prompt": "fail explicitly", "subagent_type": "explore"}, "failure-agent")),
            ValueError("intentional deterministic provider failure"),
            response(text="failure disclosed"),
        ]
        session = SessionRuntime(cwd, storage_home=root / "storage")
        agent = make_agent(cwd, session, ScriptedModel(turns))
        try:
            result = await agent.run("Check handoff and failure propagation.")
            require(result.stop_reason.value == "success", result.final_text)
            records = session.latest_agents()
            require(sorted(record.status.value for record in records) == ["completed", "failed"], "子代理失败状态没有持久化")
            outputs = finished_tools(session)
            require(outputs[1]["metadata"].get("status") == "error", "失败在父 tool result 中丢失")
            payloads = []
            for record in sorted(records, key=lambda record: record.status.value):
                path = session.session_dir / record.result_ref
                data = json.loads(path.read_text())
                require(all(key in data for key in ("status", "headline", "evidence_refs", "transcript_ref", "agent_id", "usage")), "handoff 缺少结构化字段")
                require(isinstance(data["evidence_refs"], list) and isinstance(data["usage"], dict), "handoff 字段类型错误")
                payloads.append(data)
            require("file:evidence.txt" in payloads[0]["evidence_refs"], "证据没有回传")
            require(payloads[1]["status"] == "error", "失败 handoff 被伪装为成功")
            return {"workers": 2, "failed_workers": 1, "evidence_roundtrip": True, "provider_calls": len(agent.provider.requests)}
        finally:
            await shutdown(agent)
    if case == "tool_contract":
        py = shlex.quote(sys.executable)
        calls = [
            call("Write", {"file_path": str(cwd / "invalid.txt")}, "invalid"),
            call("Bash", {"command": f"{py} -c 'import threading; threading.Event().wait(2)'", "timeout": 50}, "timeout"),
            call("Bash", {"command": f"{py} -c 'print(\"x\" * 10000)' "}, "large"),
        ]
        cfg = config(tool_output_limit=1000, shell_config=ShellConfig(environment="minimal", allow_unsandboxed_fallback=False, background_on_timeout=False, max_output_chars=1000))
        result = await run_calls(cwd, root, calls, run_config=cfg, approval=approve)
        outputs = result["tools"]
        require(outputs[0]["metadata"].get("error_type") == "validation_error", "Pydantic 参数校验未生效")
        require(not (cwd / "invalid.txt").exists(), "无效参数造成文件副作用")
        require(outputs[1]["metadata"].get("timed_out") is True and outputs[1]["status"] == "error", "timeout 没有结构化返回")
        large = outputs[2]
        require(large["metadata"].get("truncated") or large["metadata"].get("truncated_for_model"), "大输出缺少 truncation 标记")
        ref = large["metadata"].get("output_ref") or large["metadata"].get("artifact_ref")
        require(ref, "完整输出 artifact 丢失")
        require(len(large["result"]) < 2500, "输出限长失效")
        return {"validation_error": True, "timed_out": True, "truncated": True, "output_chars": len(large["result"]), "provider_calls": result["provider_calls"]}
    if case == "mcp_protocol":
        cfg = McpConfig(servers={"eval": McpServerConfig(
            command=sys.executable, args=["-m", "agentlab.evals.runtime_eval.mcp_server"],
            always_load=True, timeout=5, plan_safe_tools=["echo", "fail"],
        )})
        manager = McpManager(cwd, cfg)
        session = SessionRuntime(cwd, storage_home=root / "storage")
        provider = ScriptedModel([
            response(call("mcp__eval__echo", {"text": "protocol-ok"}, "echo")),
            response(call("mcp__eval__fail", {}, "fail")),
            response(text="MCP checked"),
        ])
        agent = make_agent(cwd, session, provider, registry=create_default_registry(cwd, mcp_manager=manager))
        try:
            result = await agent.run("Call the mock stdio server through the real MCP client.")
            require(result.stop_reason.value == "success", result.final_text)
            outputs = finished_tools(session)
            require(outputs[0]["status"] == "ok" and "protocol-ok" in outputs[0]["result"], "MCP 正常响应没有回填")
            require(outputs[1]["status"] == "error", "MCP 异常响应被误判成功")
            require(all(output["metadata"].get("mcp") for output in outputs), "MCP metadata 丢失")
            return {"transport": "real stdio JSON-RPC / mock server", "normal": "ok", "abnormal": "error", "provider_calls": len(provider.requests)}
        finally:
            await manager.close()
            await shutdown(agent)
    raise ValueError(case)

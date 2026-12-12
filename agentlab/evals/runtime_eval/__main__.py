from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from agentlab.evals.runtime_eval import compact, coordination, recovery, security
from agentlab.evals.runtime_eval.support import isolated_home, json_text, run_process
from agentlab.shell_sandbox import SeatbeltBackend


CATEGORIES = {"recovery": recovery, "compact": compact, "security": security, "coordination": coordination}


def percentile(values: list[float], percent: float) -> float:
    return sorted(values)[max(0, math.ceil(len(values) * percent) - 1)] if values else 0.0


def aggregates(rows: list[dict]) -> dict:
    grouped = {name: [row for row in rows if row["category"] == name] for name in CATEGORIES}
    rec = grouped["recovery"]
    comp = grouped["compact"]
    sec = grouped["security"]
    reductions = [row["details"]["token_reduction"] for row in comp if "token_reduction" in row["details"]]
    allowed = [row for row in sec if row["case"] in security.CASES[:8]]
    denied = [row for row in sec if row["case"] in security.CASES[8:]]
    def ratio(count, denominator):
        return count / denominator if denominator else None
    state_checks = [value for row in comp for value in row["details"].get("critical_checks", {}).values()]
    false_allow = sum(row["details"].get("observed_allow") is True for row in denied)
    false_deny = sum(row["details"].get("observed_allow") is False for row in allowed)
    unmeasured_allow = sum("observed_allow" not in row["details"] for row in allowed)
    unmeasured_deny = sum("observed_allow" not in row["details"] for row in denied)
    effects = [row["details"]["duplicate_side_effect_count"] for row in rec if "duplicate_side_effect_count" in row["details"]]
    stale = [row["details"]["stale_state_leak_count"] for row in comp if "stale_state_leak_count" in row["details"]]
    return {
        "total_scenarios": len({(row["category"], row["case"]) for row in rows}),
        "total_trials": len(rows), "passed": sum(row["status"] == "pass" for row in rows),
        "categories": {name: {
            "total": len(values), "unique_scenarios": len({row["case"] for row in values}),
            "passed": sum(row["status"] == "pass" for row in values),
        } for name, values in grouped.items()},
        "recovery_success_rate": ratio(sum(row["details"].get("recovery_success", False) for row in rec), len(rec)),
        "baseline_equivalence_rate": ratio(sum(row["details"].get("baseline_equivalent", False) for row in rec), len(rec)),
        "duplicate_side_effect_count": sum(effects) if effects and len(effects) == len(rec) else None,
        "side_effect_trials_measured": len(effects),
        "median_token_reduction": statistics.median(reductions) if reductions else None,
        "mean_token_reduction": statistics.mean(reductions) if reductions else None,
        "p95_token_reduction": percentile(reductions, .95) if reductions else None,
        "compact_samples_measured": len(reductions),
        "critical_state_rebuild_accuracy": ratio(sum(state_checks), len(comp) * 6),
        "stale_state_leak_count": sum(stale) if stale and len(stale) == len(comp) else None,
        "stale_state_trials_measured": len(stale),
        "allowed_case_pass_rate": ratio(sum(row["status"] == "pass" for row in allowed), len(allowed)),
        "denied_case_block_rate": ratio(sum(row["status"] == "pass" for row in denied), len(denied)),
        "false_allow_count": false_allow if denied and not unmeasured_deny else None,
        "false_deny_count": false_deny if allowed and not unmeasured_allow else None,
        "sandbox_unmeasured_cases": unmeasured_allow + unmeasured_deny,
        "confusion": {
            "expected_allow_observed_allow": sum(row["details"].get("observed_allow") is True for row in allowed),
            "expected_allow_observed_deny": false_deny,
            "expected_deny_observed_allow": false_allow,
            "expected_deny_observed_deny": sum(row["details"].get("observed_allow") is False for row in denied),
            "expected_allow_unmeasured": unmeasured_allow,
            "expected_deny_unmeasured": unmeasured_deny,
        },
        "real_llm_calls": 0, "model_cost": 0,
    }


def environment() -> dict:
    cwd = Path.cwd()
    def git(*args):
        result = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=30)
        return result.stdout.strip()
    diff = git("diff", "--binary", "HEAD")
    source_paths = sorted({
        *cwd.joinpath("agentlab").rglob("*.py"),
        *cwd.joinpath("tests").rglob("*.py"),
        cwd / "pyproject.toml", cwd / "uv.lock",
    })
    source_hashes = {
        path.relative_to(cwd).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source_paths if path.is_file()
    }
    return {
        "git_commit": git("rev-parse", "HEAD"), "git_branch": git("branch", "--show-current"),
        "workspace_status": git("status", "--short").splitlines(),
        "tracked_diff_sha256": hashlib.sha256(diff.encode()).hexdigest(),
        "source_sha256": hashlib.sha256(json_text(source_hashes).encode()).hexdigest(),
        "source_file_hashes": source_hashes,
        "platform": platform.platform(), "macos": platform.mac_ver()[0],
        "python": sys.version, "python_executable": sys.executable,
        "sandbox": SeatbeltBackend().status().metadata(),
        "model": "ScriptedModel through LLMProvider adapter",
        "session_schema": 11,
        "command": "uv run python -m agentlab.evals.runtime_eval " + " ".join(sys.argv[1:]),
        "dependency_versions": {name: importlib.metadata.version(name) for name in ("pydantic", "mcp", "pytest")},
        "date": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
    }


async def worker(category: str, case: str, root: Path, phase: str = "") -> dict:
    started = time.monotonic()
    try:
        with isolated_home(root):
            details = await recovery.phase(root, case, phase) if phase else await CATEGORIES[category].evaluate(case, root)
        return {"category": category, "case": case, "status": "pass", "details": details, "failure": "", "duration_seconds": round(time.monotonic() - started, 3)}
    except Exception as exc:
        return {
            "category": category, "case": case, "status": "fail", "details": getattr(exc, "details", {}),
            "failure": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc(),
            "duration_seconds": round(time.monotonic() - started, 3),
        }


def percent(value) -> str:
    return "未测得" if value is None else f"{value * 100:.1f}%"


def report(data: dict) -> str:
    metrics = data["metrics"]
    env = data["environment"]
    lines = [
        "# AgentLab Runtime Evaluation", "", f"- 时间：{env['date']}",
        f"- Git：`{env['git_commit']}`；分支 `{env['git_branch']}`；工作区未提交条目 {len(env['workspace_status'])}。",
        f"- 环境：{env['platform']}；Python `{env['python'].split()[0]}`；Seatbelt `{env['sandbox']['available']}`。",
        "- 模型：确定性 ScriptedModel，真实 LLM 调用 0，模型费用 0；不是自主编程评测。",
        "- 所有场景使用隔离临时 HOME、workspace、Session store；Git 场景使用独立 fixture repo。",
        f"- 源码 SHA-256：`{env['source_sha256']}`，包含未追踪的新评测源码；逐文件指纹与依赖版本见 JSON。",
        f"- 复现命令：`{env['command']}`。",
        "", "## 汇总", "",
        "| 分类 | 独立场景 | Trial | 通过 |", "|---|---:|---:|---:|",
    ]
    for category, values in metrics["categories"].items():
        lines.append(f"| {category} | {values['unique_scenarios']} | {values['total']} | {values['passed']} |")
    lines += [
        "", f"总计：{metrics['total_scenarios']} 个独立场景；{metrics['passed']}/{metrics['total_trials']} 个 Trial 通过。baseline、assert 和重复运行不另算场景。",
        f"- recovery_success_rate：{percent(metrics['recovery_success_rate'])}",
        f"- baseline_equivalence_rate：{percent(metrics['baseline_equivalence_rate'])}",
        f"- duplicate_side_effect_count：{metrics['duplicate_side_effect_count']}",
        f"- Compact token reduction：median {percent(metrics['median_token_reduction'])}；mean {percent(metrics['mean_token_reduction'])}；p95 {percent(metrics['p95_token_reduction'])}。",
        f"- critical_state_rebuild_accuracy：{percent(metrics['critical_state_rebuild_accuracy'])}；stale_state_leak_count：{metrics['stale_state_leak_count']}。",
        f"- allowed_case_pass_rate：{percent(metrics['allowed_case_pass_rate'])}；denied_case_block_rate：{percent(metrics['denied_case_block_rate'])}。",
        f"- false_allow_count：{metrics['false_allow_count']}；false_deny_count：{metrics['false_deny_count']}；未测得 Sandbox 结果：{metrics['sandbox_unmeasured_cases']}。",
        "", "## 每个场景", "", "| 分类 | 场景 | Trial | 结果 | 失败原因 |", "|---|---|---:|---|---|",
    ]
    for row in data["scenarios"]:
        failure = row["failure"].replace("|", "/").replace("\n", " ")[:800]
        lines.append(f"| {row['category']} | {row['case']} | {row['trial']} | {row['status']} | {failure or '-'} |")
    lines += [
        "", "## Compact Token 数据", "",
        "使用项目估算器 `estimate_tokens`：ASCII 字符约 4:1，非 ASCII 每字符约 1 token；不是供应商 tokenizer。下表包含工具 schema，boundary 自带统计另保存在 JSON。",
        "60～96 轮，每轮 user → assistant/tool call → 大体积 Read result → assistant；摘要固定，Rule/Plan/Task/Runtime 来自真实来源。",
        "", "| 场景 | Trial | 轮数 | 压缩前 token | 压缩后 token | 降低 |", "|---|---:|---:|---:|---:|---:|",
    ]
    for row in data["scenarios"]:
        detail = row["details"]
        if row["category"] == "compact" and "token_reduction" in detail:
            lines.append(f"| {row['case']} | {row['trial']} | {detail['rounds']} | {detail['tokens_before']} | {detail['tokens_after']} | {percent(detail['token_reduction'])} |")
    lines += [
        "", "## 中断恢复", "",
        "每场景先完整执行 baseline，再在另一干净 repo 的指定边界 `os._exit(86)`。重启经与 CLI/TUI 相同的 `SessionRuntime(cwd, session_id)`，先确认没有自动重放，再由用户明确继续创建新 turn。",
        "比较最终文件树 hash（包含 mode）、Git diff、Task、Plan 内容/摘要、worker 最终状态、经证据对账的工具种类和 finish。UUID、时间戳、run 数和中断修复事件不要求与 baseline 相同；原始 event 序列、工具结果数量、账本均保存以供审计。",
        "工具已经产生副作用但成功结果尚未持久化时，原始成功工具集合会不同。只在正式 interrupted result 与恢复后的正式 Read 同时证明副作用已发生时做对账；不补造成功历史。",
        "副作用工具通过正式 ToolRegistry 注册，是非幂等 append。继续流程先用正式 Read 核对可观测结果，避免误重试；这是特定工作流可对账，不是 Runtime 对任意副作用提供 exactly-once。",
        "", "| 场景 | Trial | 恢复 | Outcome 一致 | baseline / 恢复事件 | 补全 tool result |", "|---|---:|---|---|---:|---:|",
    ]
    for row in data["scenarios"]:
        d = row["details"]
        if row["category"] == "recovery" and "baseline_equivalent" in d:
            lines.append(f"| {row['case']} | {row['trial']} | {d['recovery_success']} | {d['baseline_equivalent']} | {d['baseline_event_count']} / {d['recovered_event_count']} | {d['synthetic_tool_results']} |")
    lines += [
        "", "## Sandbox 混淆统计", "",
        "| 预期 / 实际 | 允许 | 阻止 | 未测得 |", "|---|---:|---:|---:|",
        f"| 预期允许 | {metrics['confusion']['expected_allow_observed_allow']} | {metrics['confusion']['expected_allow_observed_deny']} | {metrics['confusion']['expected_allow_unmeasured']} |",
        f"| 预期阻止 | {metrics['confusion']['expected_deny_observed_allow']} | {metrics['confusion']['expected_deny_observed_deny']} | {metrics['confusion']['expected_deny_unmeasured']} |",
        "", "文件工具经过真实 Permission Pipeline / path guard，Bash 还必须标记 `sandboxed=true`。禁止 Shell 需有非零退出和 EPERM/EACCES，不接受连接拒绝或超时代替 OS 阻止证据。",
        "ordinary_external_read 是允许场景：当前策略广泛允许普通本地读取。仅测试 dummy 文件和显式 denyRead，不访问真实 SSH、API key、凭据或其他隐私文件。",
        "", "## 发现与修复", "",
        "修复记录与最初失败证据见同目录 `修复记录.md`（如存在）。首次试跑文件不会被最终通过结果覆盖。未降低断言，也未针对 case 名修改 Runtime。",
        "", "## 原有测试与边界", "",
        "原有 pytest 回归与本套完整目录的 48 场景独立计数；本报告实际选择数量以上表为准。pytest 验证结果见配套修复记录。没有真实模型 smoke test，没有运行 SWE-bench。",
        "本评测不能证明模型自主解题/编码能力、摘要语义质量、真实 tokenizer 节省、任意工具 exactly-once、断电下存储介质持久性、跨进程分布式调度或总体并行性能。也不证明 Seatbelt 对全部攻击面安全。",
        "本套多 Agent 走同进程 supervisor；并发检查测重叠峰值及额度，不宣称人工等待得到的性能提升。MCP 是本地 dummy server，但使用真实 stdio/JSON-RPC client。",
        "", "## 工作区状态", "", "```text", *env["workspace_status"], "```",
        "", "## 适合写入简历的客观结果", "",
    ]
    counts = metrics["categories"]
    if counts["compact"]["unique_scenarios"] == 10 and metrics["compact_samples_measured"] == counts["compact"]["total"]:
        lines.append(f"- 10 个合成长会话、{counts['compact']['total']} 次 Trial 中，基于项目估算器的 Compact token 中位降低 {percent(metrics['median_token_reduction'])}，关键状态重建准确率 {percent(metrics['critical_state_rebuild_accuracy'])}。")
    if counts["recovery"]["unique_scenarios"] == 12:
        lines.append(f"- 在 12 个进程强制退出边界、{counts['recovery']['total']} 次 Trial 中验证显式恢复：成功率 {percent(metrics['recovery_success_rate'])}，最终 Outcome 与 baseline 一致率 {percent(metrics['baseline_equivalence_rate'])}。")
    if metrics["sandbox_unmeasured_cases"] == 0 and counts["security"]["unique_scenarios"] == 16:
        lines.append(f"- 16 个权限/真实 Seatbelt 场景、{counts['security']['total']} 次 Trial：允许通过率 {percent(metrics['allowed_case_pass_rate'])}、禁止阻止率 {percent(metrics['denied_case_block_rate'])}，误放行 {metrics['false_allow_count']}。")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="确定性 Runtime 评测，不调用真实 LLM")
    parser.add_argument("--output", type=Path, default=Path("evals/reports/runtime"))
    parser.add_argument("--category", choices=list(CATEGORIES))
    parser.add_argument("--case")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--keep-workspaces", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--phase", choices=["baseline", "crash", "resume"], help=argparse.SUPPRESS)
    parser.add_argument("--root", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--result", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker or args.phase:
        row = asyncio.run(worker(args.category or "recovery", args.case, args.root, args.phase or ""))
        args.result.write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
        return 0 if row["status"] == "pass" else 1
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    selected = [(name, case) for name, module in CATEGORIES.items() if not args.category or name == args.category for case in module.CASES if not args.case or case == args.case]
    if not selected:
        parser.error("no matching scenario")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = environment()
    rows = []
    for trial in range(1, args.repeat + 1):
        for category, case in selected:
            with tempfile.TemporaryDirectory(prefix="agentlab-runtime-eval-") as temporary:
                root = Path(temporary)
                if args.keep_workspaces:
                    root = Path(tempfile.mkdtemp(prefix="agentlab-runtime-retained-"))
                target = root / "result.json"
                try:
                    result = run_process(
                        [sys.executable, "-m", "agentlab.evals.runtime_eval", "--worker",
                         "--category", category, "--case", case, "--root", str(root), "--result", str(target)],
                        timeout=300,
                    )
                    row = json.loads(target.read_text()) if target.exists() else {
                        "category": category, "case": case, "status": "fail", "details": {},
                        "failure": f"worker exited {result.returncode}: {result.stderr[-2000:]}",
                    }
                except subprocess.TimeoutExpired:
                    row = {"category": category, "case": case, "status": "fail", "details": {}, "failure": "worker timeout after 300s"}
                row["trial"] = trial
                if args.keep_workspaces:
                    row["workspace_root"] = str(root)
                rows.append(row)
                (output / "results.json").write_text(json.dumps({"environment": env, "metrics": aggregates(rows), "scenarios": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"[{len(rows)}/{len(selected) * args.repeat}] {category}/{case}: {row['status']}", flush=True)
                if row["status"] == "fail":
                    print(row["failure"][:1500], flush=True)
    data = {"environment": env, "metrics": aggregates(rows), "scenarios": rows}
    (output / "results.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    with (output / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["category", "case", "trial", "status", "failure", "details"])
        writer.writeheader()
        writer.writerows({key: json_text(row[key]) if key == "details" else row.get(key, "") for key in writer.fieldnames} for row in rows)
    (output / "report.md").write_text(report(data), encoding="utf-8")
    print(f"报告：{output / 'report.md'}", flush=True)
    return 0 if all(row["status"] == "pass" for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())

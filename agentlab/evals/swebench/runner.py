"""Resumable dev runs, prediction export and independent official grading."""

from __future__ import annotations

import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from agentlab.evals.swebench.data import data_digest, load_dev, select_rows
from agentlab.evals.swebench.docker import DockerBackend, run_harness, source_digest
from agentlab.evals.swebench.models import GenerationResult, RunConfig, Task, WorkerRequest, estimated_cost
from agentlab.providers.catalog import resolve_model
from agentlab.providers.connections import resolve_api_key
from agentlab.storage._atomic import LifecycleLock, atomic_write_json


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SwebenchRunner:
    def __init__(self, project: Path | None = None, *, backend=None, emit=print) -> None:
        self.project = (project or Path(__file__).resolve().parents[3]).resolve()
        self.root = self.project / ".agentlab/evals/swebench"
        self.cache = self.root / "cache"
        self.backend = backend or DockerBackend(self.project, self.cache)
        self.emit = emit

    def run_path(self, run_id: str) -> Path:
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", run_id):
            raise ValueError("run id 只能包含字母、数字、下划线和连字符。")
        return self.root / "runs" / run_id

    def prepare(self, config: RunConfig, *, images: bool = False, check: bool = False) -> list[dict]:
        rows = select_rows(load_dev(self.cache), config.instance_ids)
        self.emit(f"已固定 Lite dev 数据：{len(rows)}/23 题，revision {config.revision[:12]}。")
        if images or check:
            # Harness subprocesses may read this much later. A concurrent
            # single-task preflight must not replace another preparation's rows.
            dataset = self.cache / "prepare-datasets" / f"{data_digest(rows)}.json"
            atomic_write_json(dataset, rows)
            runtime = self.backend.prepare_runtime(config.arch)
            for row in rows:
                self.emit(f"准备 Docker 环境：{row['instance_id']}")
                artifact = self.cache / "images" / config.arch / row["instance_id"]
                image = self.backend.prepare_task(row, config.arch, runtime, dataset, artifact)
                if check:
                    result = self.backend.generate(WorkerRequest(task=Task.from_row(row), config=config, check_only=True), image,
                                                   artifact / f"check-{uuid4().hex[:8]}")
                    if result.status != "check":
                        raise RuntimeError(f"容器检查失败：{result.error}")
                    self.emit(result.final_text)
        return rows

    def create_run(self, config: RunConfig, *, limit: int | None = None) -> str:
        resolve_model(config.model, config.provider).effort(config.effort)
        self.require_key(config)  # fail before spending time on image builds
        rows = select_rows(load_dev(self.cache), config.instance_ids, limit)
        config = config.model_copy(update={"instance_ids": [row["instance_id"] for row in rows]})
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:8]
        root = self.run_path(run_id)
        root.mkdir(parents=True)
        atomic_write_json(root / "dataset.json", rows)
        atomic_write_json(root / "manifest.json", {"run_id": run_id, "created_at": now(), "config": config.model_dump(),
                                                  "dataset_sha256": data_digest(rows), "source_sha256": source_digest(self.project), "runtime": None})
        self.emit(f"运行编号：{run_id}；中断后用 swebench resume {run_id} 继续。")
        return run_id

    def require_key(self, config: RunConfig) -> str:
        credential = resolve_api_key(config.provider, cwd=self.project)
        if not credential.api_key:
            raise ValueError(f"没有配置 {config.provider} API key，请先在 AgentLab /providers 中配置或设置对应环境变量。")
        return credential.api_key

    def load_run(self, run_id: str) -> tuple[Path, dict, RunConfig, list[dict]]:
        root = self.run_path(run_id)
        manifest = json.loads((root / "manifest.json").read_text())
        config = RunConfig.model_validate(manifest["config"])
        rows = json.loads((root / "dataset.json").read_text())
        if data_digest(rows) != manifest["dataset_sha256"] or [row["instance_id"] for row in rows] != config.instance_ids:
            raise ValueError("运行数据快照校验失败。")
        return root, manifest, config, rows

    @staticmethod
    def recover_generation(case: Path) -> GenerationResult | None:
        attempts = sorted((case / "attempts").glob("*"), key=lambda p: int(p.name))
        if not attempts:
            return None
        latest = attempts[-1]
        # A worker may finish after a host restart already marked it interrupted.
        # Its durable final output supersedes that provisional host diagnosis.
        for path in (latest / "output/generation.json", latest / "generation.json"):
            if path.exists():
                generation = GenerationResult.model_validate_json(path.read_text())
                atomic_write_json(latest / "generation.json", generation.model_dump())
                return generation
        # A launched process with no final result may have been billed. Resume
        # must never silently start a second paid attempt for the same question.
        if (latest / "started.json").exists():
            generation = GenerationResult(instance_id=case.name, status="interrupted", error="上次作答未留下最终结果；用 --retry-errors 显式重试。", usage={"usage_known": False})
            atomic_write_json(latest / "generation.json", generation.model_dump())
            return generation
        return None

    def execute(self, run_id: str, *, retry_errors: bool = False, grade_only: bool = False) -> dict:
        root, manifest, config, rows = self.load_run(run_id)
        with LifecycleLock(root / ".run.lock"):
            new_attempts = 0
            try:
                for index, row in enumerate(rows, 1):
                    case = root / "instances" / row["instance_id"]
                    case.mkdir(parents=True, exist_ok=True)
                    generation = self.recover_generation(case)
                    passed = (case / "result.json").exists() and json.loads((case / "result.json").read_text()).get("resolved") is True
                    retry = retry_errors and not passed and generation is not None and generation.status in {"error", "timeout", "interrupted"}
                    generated_now = False
                    self.emit(f"[{index}/{len(rows)}] {row['instance_id']}")
                    if (generation is None or retry) and not grade_only:
                        if config.max_new_attempts is not None and new_attempts >= config.max_new_attempts:
                            self.emit("达到本轮小批量检查点；核对当前结果后再 resume。")
                            break
                        if config.max_cost is not None:
                            spend = self.write_report(run_id)
                            upper_bound = spend["cost_upper_bound"]
                            if upper_bound is None:
                                self.emit("存在没有可信费用上界的作答，停止后续付费调用；已有补丁仍可单独评分。")
                                break
                            if upper_bound + config.max_cost > config.max_run_cost:
                                self.emit("剩余额度不足以预留下一次完整作答，停止付费执行。")
                                break
                        key = self.require_key(config)
                        atomic_write_json(case / "timing.json", {"started_at": now()})
                        if manifest["runtime"] is None:
                            if source_digest(self.project) != manifest["source_sha256"]:
                                raise ValueError("源码已变化且运行镜像尚未冻结，请新建一次运行。")
                            manifest["runtime"] = self.backend.prepare_runtime(config.arch)
                            atomic_write_json(root / "manifest.json", manifest)
                        try:
                            image = self.backend.prepare_task(row, config.arch, manifest["runtime"], root / "dataset.json",
                                                              self.cache / "images" / config.arch / row["instance_id"])
                            attempts = list((case / "attempts").glob("*"))
                            attempt = case / "attempts" / str(max((int(path.name) for path in attempts), default=0) + 1)
                            attempt.mkdir(parents=True)
                            atomic_write_json(attempt / "started.json", {"started_at": now(), "image": image})
                            new_attempts += 1
                            generated_now = True
                            try:
                                generation = self.backend.generate(WorkerRequest(task=Task.from_row(row), config=config), image, attempt, key)
                            except Exception as exc:
                                generation = self.recover_generation(case) or GenerationResult(instance_id=row["instance_id"], status="error", usage={"usage_known": False})
                                # Recovery's provisional interruption must not
                                # erase the original Docker/launcher exception.
                                detail = str(exc).replace(key, "[REDACTED]")
                                generation.error = "\n".join(filter(None, (generation.error, f"Host launcher: {detail}")))
                            atomic_write_json(attempt / "generation.json", generation.model_dump())
                        except Exception as exc:
                            atomic_write_json(case / "result.json", {"instance_id": row["instance_id"], "status": "environment_error", "error": str(exc).replace(key, "[REDACTED]"), "resolved": None})
                            self.emit(f"环境准备失败：{str(exc).replace(key, '[REDACTED]')}")
                            if config.stop_on_failure:
                                self.emit("遇到环境故障，停止派发后续题目。")
                                break
                            continue
                    if generation is not None:
                        existing = json.loads((case / "result.json").read_text()) if (case / "result.json").exists() else {}
                        if existing.get("resolved") is not None and existing.get("generation") == generation.model_dump():
                            # Resuming must not move completed tasks' finish
                            # timestamps or inflate their wall-clock duration.
                            self.emit(f"  保留已有评分：{existing['status']}")
                        else:
                            self.grade_case(root, config, row, case, generation)
                    else:
                        self.emit("尚未作答。")
                    self.write_report(run_id)
                    if generated_now and config.stop_on_failure:
                        verdict = json.loads((case / "result.json").read_text())
                        if verdict.get("resolved") is not True:
                            self.emit("当前作答未通过，停止派发后续题目，先检查失败原因。")
                            break
            finally:
                self.write_report(run_id)
        return self.write_report(run_id)

    def grade_case(self, root: Path, config: RunConfig, row: dict, case: Path, generation: GenerationResult) -> None:
        result = {"instance_id": row["instance_id"], "generation": generation.model_dump(), "resolved": None, "status": "grading_error"}
        prediction = {"instance_id": row["instance_id"], "model_name_or_path": f"agentlab/{config.model}-{config.effort}", "model_patch": generation.patch}
        atomic_write_json(case / "prediction.json", prediction)
        if not generation.patch.strip():
            result.update(status="empty_patch" if generation.status == "generated" else "generation_error", resolved=False)
        else:
            try:
                grading = run_harness(root, "grade", root / "dataset.json", row["instance_id"], config.arch,
                                      case / "grading.json", prediction=case / "prediction.json", timeout=config.test_timeout)
                result.update(status="resolved" if grading["resolved"] else "unresolved", resolved=grading["resolved"], grading=grading)
            except Exception as exc:
                result["error"] = str(exc)
        if (case / "timing.json").exists():
            timing = json.loads((case / "timing.json").read_text())
            result.update(started_at=timing["started_at"], finished_at=now())
            result["wall_clock_seconds"] = round((datetime.fromisoformat(result["finished_at"]) - datetime.fromisoformat(result["started_at"])).total_seconds(), 3)
        atomic_write_json(case / "result.json", result)
        self.emit(f"  {result['status']}；Agent 停止原因：{generation.stop_reason or generation.status}")

    def write_report(self, run_id: str) -> dict:
        root, manifest, config, rows = self.load_run(run_id)
        results = []
        attempts = []
        predictions = []
        for row in rows:
            case = root / "instances" / row["instance_id"]
            if (case / "result.json").exists():
                results.append(json.loads((case / "result.json").read_text()))
            for path in sorted((case / "attempts").glob("*/generation.json")):
                attempts.append(GenerationResult.model_validate_json(path.read_text()))
            if (case / "prediction.json").exists():
                predictions.append(json.loads((case / "prediction.json").read_text()))
        unknown_usage = sum(not attempt.usage.get("usage_known", True) for attempt in attempts)
        costs = [estimated_cost(attempt.usage, config) for attempt in attempts]
        bounds = [cost if cost is not None else attempt.reserved_cost_upper_bound for attempt, cost in zip(attempts, costs)]
        summary = {"run_id": run_id, "dataset": config.dataset, "split": "dev", "revision": config.revision,
                   "model": config.model, "effort": config.effort, "total": len(rows), "full_dev_count": 23,
                   "resolved": sum(result.get("resolved") is True for result in results),
                   "unresolved": sum(result.get("resolved") is False for result in results),
                   "pending": len(rows) - len(results), "errors": sum(result["status"].endswith("error") for result in results),
                   "generation_attempts": len(attempts), "unknown_usage_attempts": unknown_usage,
                   "input_tokens": sum(int(attempt.usage.get("input_tokens", 0)) for attempt in attempts),
                   "output_tokens": sum(int(attempt.usage.get("output_tokens", 0)) for attempt in attempts),
                   "cached_input_tokens": sum(min(int(attempt.usage.get("input_tokens", 0)), max(int(attempt.usage.get("cache_hit_tokens", 0)), int(attempt.usage.get("cache_read_tokens", 0)))) for attempt in attempts),
                   "model_calls": sum(attempt.model_calls for attempt in attempts),
                   "tool_steps": sum(attempt.tool_steps for attempt in attempts),
                   "generation_seconds": round(sum(attempt.duration_seconds for attempt in attempts), 3),
                   "estimated_cost": sum(costs) if attempts and all(cost is not None for cost in costs) else None,
                   "cost_upper_bound": sum(bounds) if all(bound is not None for bound in bounds) else None,
                   "estimated_cost_usd": round(sum(costs), 6) if config.currency == "USD" and attempts and all(cost is not None for cost in costs) else None,
                   "currency": config.currency, "max_run_cost": config.max_run_cost,
                   "source_sha256": manifest["source_sha256"], "results": results}
        atomic_write_json(root / "report.json", summary)
        atomic_write_json(root / "results.json", summary)
        columns = ("instance_id", "status", "resolved", "wall_clock_seconds", "agent_seconds", "model_calls", "input_tokens", "output_tokens",
                   "estimated_cost", "currency", "tool_calls", "compact_triggered", "subagent_count", "changed_files",
                   "patch_lines", "last_test", "finish_reason")
        with (root / "results.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            by_id = {result["instance_id"]: result for result in results}
            for row in rows:
                item = by_id.get(row["instance_id"], {})
                generation = item.get("generation", {})
                behavior = generation.get("behavior", {})
                usage = generation.get("usage", {})
                writer.writerow({"instance_id": row["instance_id"], "status": item.get("status", "pending"),
                    "resolved": item.get("resolved"), "wall_clock_seconds": item.get("wall_clock_seconds", generation.get("duration_seconds")),
                    "agent_seconds": generation.get("duration_seconds"),
                    "model_calls": generation.get("model_calls"), "input_tokens": usage.get("input_tokens"),
                    "output_tokens": usage.get("output_tokens"), "estimated_cost": estimated_cost(usage, config) if generation else None,
                    "currency": config.currency, "tool_calls": behavior.get("tool_calls", generation.get("tool_steps")),
                    "compact_triggered": behavior.get("compact_triggered"), "subagent_count": behavior.get("subagent_count"),
                    "changed_files": behavior.get("changed_files"), "patch_lines": behavior.get("patch_lines"),
                    "last_test": json.dumps(behavior.get("last_test", {}), ensure_ascii=False),
                    "finish_reason": generation.get("stop_reason")})
        (root / "predictions.jsonl").write_text("".join(json.dumps(pred, ensure_ascii=False) + "\n" for pred in predictions))
        lines = [f"# AgentLab SWE-bench Lite 开发集评测：{run_id}", "", f"- 范围：dev，{len(rows)}/23 题；每题一次作答，显式重试另计。",
                 f"- 模型：{config.provider}/{config.model}；推理强度：{config.effort}。",
                 f"- 官方测试通过：{summary['resolved']}/{len(rows)}；未通过：{summary['unresolved']}；待运行：{summary['pending']}；错误：{summary['errors']}。",
                 f"- 已记录累计 token：输入 {summary['input_tokens']}（缓存 {summary['cached_input_tokens']}），输出 {summary['output_tokens']}；作答次数 {len(attempts)}。",
                 f"- 累计主模型调用 {summary['model_calls']}，工具步骤 {summary['tool_steps']}，作答耗时 {summary['generation_seconds']} 秒（不含镜像准备和评分）。",
                 f"- 估算费用（{config.currency}）：{summary['estimated_cost']}；用量不完整的作答次数：{unknown_usage}。估算不是供应商账单。",
                 f"- 预算控制费用上界（{config.currency}）：{summary['cost_upper_bound']}；仅用于核对剩余额度，不是实际账单。",
                 f"- 数据版本：{config.revision}；源码 SHA-256：{manifest['source_sha256']}。", "",
                 "这是开发集结果，不代表 Lite 300 题测试集成绩。失败、超时和空补丁均保留在分母中；断线时可能存在供应商已计费但未返回用量的请求。", "",
                 "| 任务 | 结果 | Agent 停止原因 |", "| --- | --- | --- |"]
        by_id = {result["instance_id"]: result for result in results}
        for row in rows:
            result = by_id.get(row["instance_id"], {})
            generation = result.get("generation", {})
            lines.append(f"| {row['instance_id']} | {result.get('status', 'pending')} | {generation.get('stop_reason') or generation.get('status', '')} |")
        (root / "report.md").write_text("\n".join(lines) + "\n")
        return summary

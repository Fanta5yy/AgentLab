"""Legacy live_eval 入口；默认及 pytest 路径不会调用付费模型。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import tomllib
from uuid import uuid4

import typer

from agentlab.evals.live_eval.grading import grade
from agentlab.evals.live_eval.models import LiveConfig
from agentlab.evals.live_eval.runner import LiveRunner
from agentlab.evals.live_eval.workspace import prepare
from agentlab.storage._atomic import atomic_write_json


app = typer.Typer(
    name="agentlab-live-eval",
    help="Legacy 真实模型小任务实验；仅供历史复现，不作为当前能力评测。",
    no_args_is_help=True,
)


def load_config(path: Path | None) -> LiveConfig:
    if path is None:
        return LiveConfig()
    raw = path.read_text(encoding="utf-8")
    return LiveConfig.model_validate(json.loads(raw) if path.suffix == ".json" else tomllib.loads(raw))


@app.command("list")
def list_cases():
    """列出五个 legacy 自建任务。"""
    for case in LiveRunner().catalog.list():
        typer.echo(f"{case.spec.id}\t{case.spec.title}\t{','.join(case.spec.allowed_paths)}")


@app.command("doctor")
def doctor(config: Path | None = typer.Option(None, "--config")):
    """检查 legacy 配置的凭据、价格、预算与沙箱，不发起 API 调用。"""
    runner = LiveRunner()
    selection, errors = runner.preflight(load_config(config), live=True)
    typer.echo(f"模型：{selection.provider_id}/{selection.model_id}" if selection else "模型不可用")
    for error in errors:
        typer.echo(error)
    if errors:
        raise typer.Exit(2)
    typer.echo("预检通过；未调用模型。")


@app.command("check")
def check(output: Path | None = typer.Option(None, "--output")):
    """离线检查 legacy fixture/worktree/隐藏验收；这不是模型实测。"""
    runner = LiveRunner(output=output)
    root = runner.output / ("fixture-check-" + uuid4().hex[:8])
    root.mkdir(parents=True)
    async def execute():
        results = []
        for case in runner.catalog.list():
            artifacts = root / "artifacts" / case.spec.id
            artifacts.mkdir(parents=True)
            workspace = root / "workspaces" / case.spec.id
            sha = prepare(case, root / "repos" / case.spec.id, workspace)
            verdict = await grade(case, workspace, artifacts, 30)
            # Every unmodified fixture must fail task acceptance, not crash.
            results.append({"case_id": case.spec.id, "baseline_sha": sha, "baseline_rejected": verdict.get("kind") == "task_failure", "grading": verdict})
        return results
    results = asyncio.run(execute())
    atomic_write_json(root / "check.json", {"kind": "live_eval_fixture_check", "real_model_calls": 0, "results": results})
    for result in results:
        typer.echo(f"{result['case_id']}: {'OK' if result['baseline_rejected'] else 'ERROR'}（初始状态应验收失败）")
    typer.echo(str(root / "check.json"))
    if not all(result["baseline_rejected"] for result in results):
        raise typer.Exit(1)


@app.command("run")
def run(config: Path | None = typer.Option(None, "--config"), live: bool = typer.Option(False, "--live", help="明确启用付费模型调用。"),
        output: Path | None = typer.Option(None, "--output")):
    """复现 legacy 真实模型实验，输出 JSON 和 Markdown。"""
    try:
        report, root = asyncio.run(LiveRunner(output=output).run(load_config(config), live=live))
    except (ValueError, OSError) as exc:
        typer.echo(f"配置/目录错误：{type(exc).__name__}", err=True)
        raise typer.Exit(2) from exc
    typer.echo(f"真实调用任务 {report.executed}/{report.total}；通过 {report.passed}/{report.total}")
    for result in report.results:
        typer.echo(f"{result.case_id}: {result.status} {result.failure_reason}")
    typer.echo(str(root / "report.md"))
    if report.preflight_errors:
        raise typer.Exit(2)
    if report.passed != report.total:
        raise typer.Exit(1)


if __name__ == "__main__":
    app()

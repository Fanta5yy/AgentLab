"""评测命令入口；自建场景为 legacy，SWE-bench 子命令独立保留。"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Optional

import typer

from agentlab.config.defaults import DEFAULT_MODEL
from agentlab.evals.models import AttemptResult
from agentlab.evals.runner import EvalRunner
from agentlab.evals.swebench.cli import app as swebench_app

app = typer.Typer(
    name="agentlab-eval",
    help="评测命令：自建 list/run/report 为 legacy；swebench 独立保留。",
    no_args_is_help=False,
)

app.add_typer(swebench_app, name="swebench")


@app.callback(invoke_without_command=True)
def launcher(ctx: typer.Context) -> None:
    """保留无子命令时的 legacy 自建场景选择器。"""

    if ctx.invoked_subcommand is not None:
        return
    runner = EvalRunner()
    cases = runner.catalog.list_cases()
    if not cases:
        typer.echo("没有找到评测任务。", err=True)
        raise typer.Exit(1)
    typer.echo("\n选择一次 AgentLab 体验测试（legacy 历史实验，不作为当前能力评测）：\n")
    for index, case in enumerate(cases, start=1):
        description = {
            "permission_recovery": "最适合第一次体验：shell 被拒绝后，agent 改用安全的读文件方式。",
            "bugfix_verify": "修复一个价格计算 bug，并跑测试和展示最终 diff。",
            "plan_then_execute": "先制定计划，再自动批准并完成多文件重构。",
        }.get(case.manifest.id, case.manifest.title)
        typer.echo(f"{index}. {case.manifest.title}\n   {description}")
    selected = typer.prompt("\n输入编号后按 Enter", default=1, type=int)
    if selected < 1 or selected > len(cases):
        typer.echo("编号无效。", err=True)
        raise typer.Exit(2)
    selected_case = cases[selected - 1]
    typer.echo("\n即将打开评测 TUI。任务会自动开始，结束后可直接查看执行过程和结果。\n")
    run_cases(case_id=selected_case.manifest.id, suite=None, model=DEFAULT_MODEL, headless=False, repeat=1)


@app.command("list")
def list_cases() -> None:
    """列出 legacy 自建场景，仅供历史复现。"""

    cases = EvalRunner().catalog.list_cases()
    if not cases:
        typer.echo("No evaluation cases found.")
        return
    for case in cases:
        tags = ",".join(case.manifest.tags)
        typer.echo(f"{case.manifest.id}\t{case.manifest.language}\t{case.manifest.title}\t{tags}")


@app.command("run")
def run_cases(
    case_id: Optional[str] = typer.Argument(None, help="Case id to run."),
    suite: Optional[str] = typer.Option(None, "--suite", help="Suite name. V1 supports smoke."),
    model: str = typer.Option(DEFAULT_MODEL, "--model", "-m"),
    headless: bool = typer.Option(False, "--headless", help="Run without the Textual UI."),
    repeat: int = typer.Option(1, "--repeat", min=1, max=20),
) -> None:
    """运行 legacy 自建场景，仅供历史复现，不作为当前能力成绩。"""

    runner = EvalRunner()
    if suite and case_id:
        raise typer.BadParameter("CASE_ID and --suite are mutually exclusive")
    if suite and suite != "smoke":
        raise typer.BadParameter("V1 only supports --suite smoke")
    if (suite or repeat > 1) and not headless:
        raise typer.BadParameter("suites and --repeat > 1 require --headless")
    if suite:
        cases = runner.catalog.list_cases()
    else:
        selected = case_id or _select_case(runner)
        cases = [runner.catalog.load(selected)]
    run_id = runner.new_run_id()
    if not headless:
        attempt = runner.prepare_attempt(cases[0], eval_run_id=run_id, index=1)
        typer.echo(f"Starting eval TUI in {attempt.workspace}")
        result = runner.run_tui(attempt, model=model)
        if result is None:
            typer.echo("TUI closed before the evaluation finished.", err=True)
            raise typer.Exit(2)
        _print_result(result)
        return

    results = asyncio.run(_run_headless(runner, cases, run_id=run_id, model=model, repeat=repeat))
    report = runner.write_run_report(run_id, model, results)
    typer.echo(f"run {run_id}: {report.passed}/{report.total} passed ({report.pass_rate:.0%})")
    typer.echo(str(runner.runs_root / run_id / "run.json"))
    if report.passed != report.total:
        raise typer.Exit(1)


@app.command("report")
def show_report(target: str = typer.Argument("latest", help="Run id or latest.")) -> None:
    """查看 legacy 自建场景的历史报告。"""

    runner = EvalRunner()
    try:
        report = runner.load_report(target)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc
    typer.echo(f"run {report.run_id} | model {report.model} | {report.passed}/{report.total} passed ({report.pass_rate:.0%})")
    for path in report.attempts:
        typer.echo(path)


async def _run_headless(runner: EvalRunner, cases, *, run_id: str, model: str, repeat: int) -> list[AttemptResult]:
    results: list[AttemptResult] = []
    index = 0
    for case in cases:
        for _ in range(repeat):
            index += 1
            attempt = runner.prepare_attempt(case, eval_run_id=run_id, index=index)
            typer.echo(f"running {attempt.attempt_id}...")
            result = await runner.run_headless(attempt, model=model)
            results.append(result)
            _print_result(result)
    return results


def _select_case(runner: EvalRunner) -> str:
    cases = runner.catalog.list_cases()
    if not cases:
        raise typer.BadParameter("No evaluation cases found")
    for index, case in enumerate(cases, start=1):
        typer.echo(f"{index}. {case.manifest.id} - {case.manifest.title}")
    selected = typer.prompt("Select case", type=int)
    if selected < 1 or selected > len(cases):
        raise typer.BadParameter("Invalid case selection")
    return cases[selected - 1].manifest.id


def _print_result(result: AttemptResult) -> None:
    status = "PASS" if result.passed else "FAIL"
    detail = result.failure_reason or "all checks passed"
    typer.echo(f"{status} {result.attempt_id}: {detail}")


if __name__ == "__main__":
    app()

"""Thin CLI for an explicitly launched, paid dev evaluation."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
import shutil
import subprocess
from typing import Annotated

import typer

from agentlab.evals.swebench.data import load_dev, select_rows
from agentlab.evals.swebench.models import HARNESS_VERSION, RunConfig
from agentlab.evals.swebench.runner import SwebenchRunner

app = typer.Typer(help="运行 SWE-bench Lite 开发集（23 题）；prepare 不调用模型。", no_args_is_help=True)


def require_extra() -> None:
    try:
        installed = version("swebench")
    except PackageNotFoundError:
        raise ValueError("请先执行 uv sync --extra swebench，安装独立的评测依赖。") from None
    if installed != HARNESS_VERSION:
        raise ValueError(f"评分框架需要 swebench=={HARNESS_VERSION}，当前是 {installed}；请执行 uv sync --extra swebench。")


def runner() -> SwebenchRunner:
    require_extra()
    return SwebenchRunner(emit=typer.echo)


def finish(work: SwebenchRunner, run_id: str, summary: dict) -> None:
    typer.echo(f"Lite dev：{summary['resolved']}/{summary['total']} resolved；错误 {summary['errors']}；待运行 {summary['pending']}。")
    typer.echo(str(work.run_path(run_id) / "report.md"))


@app.command()
def doctor() -> None:
    """检查依赖和 Docker；不调用模型。"""
    work = None
    try:
        work = runner()
        info = work.backend.connect().info()
        subprocess.run(["docker", "buildx", "version"], check=True, capture_output=True)
        if not shutil.which("uv"):
            raise ValueError("需要 uv 才能导出锁定的运行依赖。")
        typer.echo(f"官方框架 {HARNESS_VERSION}；Docker {info.get('OSType')}/{info.get('Architecture')}；内存 {info.get('MemTotal', 0) / 1024**3:.1f} GiB。")
        typer.echo(f"Buildx/uv 可用；项目磁盘剩余 {shutil.disk_usage(work.project).free / 1024**3:.1f} GiB（Docker 镜像空间还受 Docker Desktop 磁盘设置限制）。")
        typer.echo("默认串行执行 x86_64 镜像；ARM 主机使用 Docker 模拟，首次准备可能较慢。")
    except Exception as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc
    finally:
        if work:
            work.backend.close()


@app.command()
def prepare(
    images: bool = typer.Option(False, "--images", help="同时准备 AgentLab runtime 和每题 Docker 镜像。"),
    check: bool = typer.Option(False, "--check", help="在所选题的容器内检查工具和目标 Python，不调用模型。"),
    arch: str = typer.Option("x86_64", help="x86_64 或 arm64（实验性）。"),
    instance_id: Annotated[list[str] | None, typer.Option("--instance-id")] = None,
    limit: Annotated[int | None, typer.Option(min=1, max=23)] = None,
) -> None:
    """下载固定版本开发集；可提前下载/构建环境，不产生模型费用。"""
    work = None
    try:
        work = runner()
        rows = select_rows(load_dev(work.cache), instance_id or [], limit)
        config = RunConfig(arch=arch, instance_ids=[row["instance_id"] for row in rows])
        work.prepare(config, images=images, check=check)
    except Exception as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc
    finally:
        if work:
            work.backend.close()


@app.command()
def run(
    model: str = typer.Option("deepseek-flash", "--model", "-m"),
    provider: str = typer.Option("deepseek", help="deepseek 或 openai。"),
    effort: str = typer.Option("high", help="推理强度。"),
    arch: str = typer.Option("x86_64"),
    instance_id: Annotated[list[str] | None, typer.Option("--instance-id")] = None,
    limit: Annotated[int | None, typer.Option(min=1, max=23)] = None,
    max_model_calls: int = typer.Option(60, min=1),
    max_tool_steps: int = typer.Option(200, min=1),
    max_total_tokens: int = typer.Option(1_000_000, min=1),
    max_output_tokens: int = typer.Option(60_000, min=1),
    agent_timeout: int = typer.Option(1200, min=1, help="每题 Agent 秒数上限。"),
    test_timeout: int = typer.Option(1800, min=1, help="每题官方测试秒数上限。"),
    input_price: Annotated[float | None, typer.Option(min=0, help="每百万未缓存输入 token 的价格（currency 单位）。")] = None,
    cache_price: Annotated[float | None, typer.Option(min=0, help="每百万缓存输入 token 的价格（currency 单位）。")] = None,
    output_price: Annotated[float | None, typer.Option(min=0, help="每百万输出 token 的价格（currency 单位）。")] = None,
    currency: str = typer.Option("USD", help="单价及费用预算的货币：USD 或 CNY。"),
    max_cost: Annotated[float | None, typer.Option(min=0.000001, help="每题每次作答的请求前费用上限。")] = None,
    max_run_cost: Annotated[float | None, typer.Option(min=0.000001, help="整场作答与显式重试的累计费用上限。")] = None,
    request_max_output_tokens: int = typer.Option(8192, min=1, max=32768),
    price_source: str = typer.Option("", help="价格来源和核对日期；费用封顶时必填。"),
    max_new_attempts: Annotated[int | None, typer.Option(min=1, max=23, help="每次 run/resume 最多新增的作答数，用于先检查再继续。")] = None,
    stop_on_failure: bool = typer.Option(False, help="作答或环境失败时立即停止派发后续题目。"),
) -> None:
    """立即开始真实模型评测：准备环境 → 作答 → 官方测试 → 报告。"""
    work = None
    try:
        work = runner()
        config = RunConfig(provider=provider, model=model, effort=effort, arch=arch, instance_ids=instance_id or [],
                           max_model_calls=max_model_calls, max_tool_steps=max_tool_steps, max_total_tokens=max_total_tokens,
                           max_output_tokens=max_output_tokens, agent_timeout=agent_timeout, test_timeout=test_timeout,
                           input_price=input_price, cache_price=cache_price, output_price=output_price,
                           currency=currency, max_cost=max_cost, max_run_cost=max_run_cost,
                           request_max_output_tokens=request_max_output_tokens, price_source=price_source,
                           max_new_attempts=max_new_attempts, stop_on_failure=stop_on_failure)
        run_id = work.create_run(config, limit=limit)
        summary = work.execute(run_id)
        finish(work, run_id, summary)
        if summary["errors"] or summary["pending"]:
            raise typer.Exit(2)
    except (ValueError, RuntimeError, OSError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc
    finally:
        if work:
            work.backend.close()


@app.command()
def resume(run_id: str, retry_errors: bool = typer.Option(False, "--retry-errors", help="显式重新作答失败/中断的题目，会再次产生模型费用。")) -> None:
    """使用冻结的配置和运行镜像继续；已完成作答不重复调用模型。"""
    work = None
    try:
        work = runner()
        summary = work.execute(run_id, retry_errors=retry_errors)
        finish(work, run_id, summary)
        if summary["errors"] or summary["pending"]:
            raise typer.Exit(2)
    except (ValueError, RuntimeError, OSError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc
    finally:
        if work:
            work.backend.close()


@app.command()
def grade(run_id: str) -> None:
    """只对已有补丁运行官方测试；不调用模型。"""
    work = None
    try:
        work = runner()
        summary = work.execute(run_id, grade_only=True)
        finish(work, run_id, summary)
        if summary["errors"] or summary["pending"]:
            raise typer.Exit(2)
    except (ValueError, RuntimeError, OSError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc
    finally:
        if work:
            work.backend.close()


@app.command()
def report(run_id: str = "latest") -> None:
    """展示开发集成绩和费用记录；不需要 Docker 或模型凭据。"""
    work = SwebenchRunner(emit=typer.echo)
    try:
        if run_id == "latest":
            runs = sorted((work.root / "runs").glob("*/manifest.json"))
            if not runs:
                raise ValueError("还没有 SWE-bench 开发集运行记录。")
            run_id = runs[-1].parent.name
        finish(work, run_id, work.write_report(run_id))
    except (ValueError, OSError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc

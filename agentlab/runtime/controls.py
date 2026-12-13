"""托管会话的显式控制。只返回面向用户的字段，绝不序列化运行时配置。"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass

from agentlab.providers.catalog import all_models, resolve_model
from agentlab.runtime.engine import AgentLabRuntime
from agentlab.security.models import PermissionDecision, PermissionMode
from agentlab.security.paths import is_protected_write_path, resolve_workspace_path
from agentlab.security.permissions import decide_tool_permission
from agentlab.shell.analysis import shell_parser_diagnostic
from agentlab.shell.config import shell_config_from_run_config
from agentlab.shell.sandbox import shell_sandbox_backend
from agentlab.workspace.diff import DiffSet, build_file_diff, unified_file
from agentlab.workspace.git_diff import GitDiffService


class ControlError(ValueError):
    """固定的用户提示，不包装内部异常。"""


@dataclass(frozen=True)
class Review:
    target: str
    preview: str


@dataclass(frozen=True)
class Choices:
    text: str
    values: tuple[str, ...]


def _allowed(runtime: AgentLabRuntime, name: str, path: str) -> bool:
    target = resolve_workspace_path(runtime.cwd, path)
    if target != runtime.cwd / path or is_protected_write_path(target, runtime.cwd):
        return False
    return decide_tool_permission(
        mode=runtime.permission_mode, tool_name=name, arguments={"file_path": str(target)},
        cwd=runtime.cwd, run_config=runtime.run_config, session_id=runtime.session_id,
    ) == PermissionDecision.ALLOW


def _review(runtime: AgentLabRuntime, name: str, arg: str) -> Review | str:
    store = runtime.store
    if name == "recovery":
        records = runtime.recovery_required_transactions()
        if not records:
            return "没有待处理的文件事务。"
        if not arg:
            return "保留当前文件并解除阻塞，请先核对工作区，再选择事务。\n" + "\n".join(
                f"/recovery {r.transaction_id}" for r in records
            )
        if arg not in {r.transaction_id for r in records}:
            raise ControlError("该事务无需恢复。")
        return Review(arg, f"事务 {arg}\n保留当前工作区的文件，解除事务阻塞并保留审计记录。")
    if runtime.recovery_required_transactions():
        raise ControlError("请先用 /recovery 处理未完成的文件事务。")
    if name == "undo":
        tx = store.transactions.latest_applied() if arg in {"", "latest"} else next(
            (t for t in store.transactions.list() if t.transaction_id == arg and t.status == "applied"), None
        )
        if not tx or not tx.files:
            return "没有匹配的可撤销文件事务。"
        target = tx.transaction_id
        files = [
            build_file_diff(path=f.path, before=f.after_content, after=f.before_content,
                            before_exists=f.after_exists, after_exists=f.before_exists)
            for f in store.get_apply_transaction(target).files
        ]
    else:
        candidates = runtime.list_rewind_candidates()
        if not candidates:
            return "还没有检查点。"
        if not arg:
            return "恢复文件到指定输入之前，保留对话。\n" + "\n".join(
                f"/rewind {c.checkpoint_id} code  ·  {c.created_at[:19]}  ·  {c.changed_files} 个文件"
                for c in candidates[:30]
            )
        target, _, mode = arg.partition(" ")
        if mode not in {"", "code"} or target not in {c.checkpoint_id for c in candidates}:
            raise ControlError("仅支持 /rewind 检查点ID code，保留当前对话。")
        files = DiffSet.from_payload(runtime.rewind_preview(target)).files
    if not files:
        return "没有需要恢复的文件。"
    if runtime.permission_mode != PermissionMode.DEFAULT or any(
        not _allowed(runtime, op, f.path) for f in files for op in ("Read", "Write")
    ):
        raise ControlError("当前权限不允许恢复这些文件。")
    diff = "\n".join(f"{f.status}  {f.path}\n{unified_file(f)}" for f in files)
    if not diff or len(diff) > 48000 or re.search(r"[\ufffd\x00-\x08\x0b-\x1f\u202a-\u202e\u2066-\u2069]", diff):
        raise ControlError("无法完整预览文件变化，已取消操作。")
    return Review(target, "仅恢复所示文件，保留聊天记录，外部副作用不会撤销。\n" + diff)


async def apply_review(runtime: AgentLabRuntime, name: str, review: Review) -> str:
    if name == "recovery":
        runtime.resolve_recovery_keep_workspace(review.target)
        return "已保留工作区并解除事务阻塞。"
    if name == "undo":
        runtime.undo(review.target)
        return "已撤销文件事务。"
    if name == "rewind":
        await runtime.rewind(review.target, mode="code")
        return "已恢复检查点中的文件，对话保持不变。"
    raise ControlError("未知的恢复操作。")


def _model(runtime: AgentLabRuntime, name: str, arg: str) -> Choices:
    selected = runtime.model_selection
    try:
        if arg:
            if name == "model":
                runtime.select_hosted_model(arg, None)
            else:
                runtime.select_hosted_model(runtime.model, None if arg == "auto" else arg)
        prefix = f"{selected.provider_id}  ·  {runtime.model}  ·  {runtime.effort}\n"
        if name == "model":
            choices = all_models(provider_id=selected.provider_id, custom_profile_id=selected.custom_profile_id)
            return Choices(prefix + "仅切换本对话，沿用当前连接。", tuple(c.model_id for c in choices))
        spec = resolve_model(runtime.model, selected.provider_id, custom_profile_id=selected.custom_profile_id)
        levels = dict.fromkeys(["auto", *(o.id for o in spec.effort_options)])
        return Choices(prefix + "auto 使用模型默认值。", tuple(levels))
    except ValueError:
        raise ControlError("模型或推理强度不可用，请先查看本连接的可选项。") from None


async def control(runtime: AgentLabRuntime, name: str, arg: str) -> str | Review | Choices:
    store = runtime.store
    if name in {"undo", "rewind", "recovery"}:
        return _review(runtime, name, arg)
    if name in {"model", "effort"}:
        return _model(runtime, name, arg)
    if name == "plan":
        if arg in {"show", "open"}:
            plan = store.latest_plan()
            return f"计划 · {plan.status}\n{plan.markdown or '尚未填写'}" if plan else "当前没有计划。"
        if arg:
            raise ControlError("用 /plan 进入计划模式，或用 /plan show 查看计划。")
        if runtime.permission_mode != PermissionMode.PLAN:
            runtime.set_permission_mode(PermissionMode.PLAN)
        return "已进入计划模式。发送任务后，可在计划审核卡片中决定是否执行。"
    if name == "compact":
        if arg == "list":
            return "\n".join(f"{r.compaction_id}  {r.before_tokens} → {r.after_tokens}" for r in store.list_compactions()) or "尚未压缩。"
        target = arg.partition(" ")[2] or "latest"
        record = store.latest_compaction() if target == "latest" else next(
            (r for r in store.list_compactions() if r.compaction_id == target), None
        )
        if not record:
            return "没有匹配的压缩记录。"
        return (f"{record.strategy}  ·  {record.before_tokens} → {record.after_tokens} tokens\n"
                f"压缩了 {record.messages_summarized} 条消息，摘要 {record.summary_tokens} tokens。")
    if name == "memory":
        if arg not in {"", "AGENTS.md"}:
            raise ControlError("仅支持 /memory AGENTS.md，创建或更新请用 /init。")
        if not _allowed(runtime, "Read", "AGENTS.md"):
            raise ControlError("当前权限不允许读取项目指令。")
        path = resolve_workspace_path(runtime.cwd, "AGENTS.md")
        if not path.is_file():
            return "尚无 AGENTS.md，可用 /init 生成。"
        with path.open(encoding="utf-8") as stream:
            return stream.read(48000) or "AGENTS.md 为空。"
    if name == "diff":
        return await _diff(runtime, arg)
    if arg and not (name == "mcp" and arg in {"tools", "refresh"}):
        raise ControlError(f"/{name} 在托管模式下仅支持查看。")
    if name in {"status", "config", "doctor", "providers"}:
        ready = runtime.provider is not None or runtime.credential_source not in {"", "missing", "none"}
        connection = "已配置，未发起网络探测" if ready else "未配置，请在终端使用 /providers"
        provider = runtime.model_selection.provider_id
        if name == "providers":
            return f"当前连接  {provider}  ·  {connection}\n凭据与地址只在本机终端管理。"
        if name == "doctor":
            parser = shell_parser_diagnostic()
            shell = shell_config_from_run_config(runtime.run_config)
            sandbox = await asyncio.to_thread(shell_sandbox_backend(shell).status)
            return (f"连接  {provider}  ·  {connection}\n"
                    f"Shell 解析器  {parser.backend if parser.available else '不可用，请检查依赖'}\n"
                    f"沙箱  {sandbox.backend}  ·  {'可用' if sandbox.available else '不可用'}\n"
                    f"会话格式  v{store.schema_version}  ·  配置诊断 {len(runtime.startup_warnings)}\n"
                    f"待恢复事务  {len(runtime.recovery_required_transactions())}")
        return (f"模型  {provider} / {runtime.model}  ·  推理 {runtime.effort}\n连接  {connection}\n"
                f"权限  {runtime.permission_mode.value}  ·  后台执行关闭\n"
                f"工作区  {runtime.cwd.name}  ·  待恢复事务 {len(runtime.recovery_required_transactions())}\n"
                f"任务 {len(store.tasks.list())}  ·  配置诊断 {len(runtime.startup_warnings)}\n"
                "使用 /model、/effort、/permissions、/sandbox 查看详情。")
    if name == "context":
        d = runtime.context_details()
        return (f"已用 {d['active_tokens']:,} / {d['effective_window']:,} tokens，剩余 {d['remaining_tokens']:,}\n"
                f"自动压缩 {d['auto_compact_threshold']:,}  ·  警告 {d['warning_threshold']:,}  ·  阻止 {d['blocking_threshold']:,}\n"
                f"已压缩 {len(store.list_compactions())} 次。使用 /compact 手动压缩。")
    if name == "permissions":
        ctx = runtime.run_config.permission_context
        rules = ctx.rules
        return (f"当前模式  {runtime.permission_mode.value}  ·  项目{'已信任' if ctx.project_trusted else '受限'}\n"
                f"允许 {len(rules.allow)}  ·  询问 {len(rules.ask)}  ·  拒绝 {len(rules.deny)}\n"
                "使用 /plan 进入计划模式。网页不能放宽权限或改写规则。")
    if name == "sandbox":
        shell = shell_config_from_run_config(runtime.run_config)
        return (f"Shell 沙箱  {shell.sandbox_backend}  ·  {'启用' if shell.enabled else '关闭'}\n"
                f"允许域名 {len(shell.network.allowed_domains)}  ·  拒绝域名 {len(shell.network.denied_domains)}\n"
                f"后台执行关闭，沙箱外重试{'需确认' if shell.allow_unsandboxed_fallback else '关闭'}。")
    if name == "tasks":
        return "\n".join(f"[{t.status}] {t.id}  {t.subject}" for t in store.tasks.list()) or "暂无任务。"
    if name == "agents":
        return "可用角色定义，托管模式关闭后台派发。\n" + "\n".join(
            p.name for p in runtime.agent_profiles().list_profiles()
        )
    if name == "bashes":
        return f"Shell 作业 {len(store.shell_jobs.list())} 个，托管模式只运行前台命令。"
    if name == "mcp":
        return "托管会话未加载 MCP 服务器，不能刷新或执行外部工具。"
    raise ControlError("不支持这条命令。")


async def _diff(runtime: AgentLabRuntime, arg: str) -> str:
    store = runtime.store
    runs = store.list_run_diff_summaries()[:20]
    if arg and not re.fullmatch(r"[TG][1-9][0-9]?", arg.upper()):
        raise ControlError("请使用 /diff 列出的编号，例如 /diff T1。")
    index = int(arg[1:]) - 1 if arg else -1
    if arg.upper().startswith("T") and index < len(runs):
        changes = DiffSet.from_payload(store.run_diff(runs[index].run_id))
        if not changes or not all(_allowed(runtime, "Read", f.path) for f in changes.files):
            raise ControlError("无法展示这次变更。")
        return changes.unified() or "无文本变化。"
    lines = ["本对话的文件事务"]
    for i, r in enumerate(runs, 1):
        lines.append(f"/diff T{i}  ·  {r.changed_files} 个文件 +{r.additions} −{r.deletions}  ·  {', '.join(r.transaction_ids)}")
    if not runs:
        lines.append("暂无变更。")
    # Git 默认会包含上级仓库，绑定子目录时仅给出本对话统计。
    root = runtime.cwd / ".git"
    if root.is_dir() and not root.is_symlink():
        service = GitDiffService(runtime.cwd)
        git = await asyncio.to_thread(service.snapshot)
        if git.is_available:
            if arg.upper().startswith("G") and index < len(git.files):
                item = git.files[index]
                if any(not _allowed(runtime, "Read", path) for path in (item.path, item.old_path) if path):
                    raise ControlError("当前权限不允许读取该文件。")
                item, diff, _ = await asyncio.to_thread(service.file_diff, item)
                if not diff:
                    return "该文件尚未跟踪、过大或没有可显示的文本差异。"
                return unified_file(diff) + ("\n… 部分内容已省略" if item.is_truncated else "")
            lines.append(f"Git 工作区  {git.total_files} 个文件 +{git.additions} −{git.deletions}")
            lines.extend(f"/diff G{i}  ·  {f.path}  +{f.additions} −{f.deletions}" for i, f in enumerate(git.files, 1))
    if arg:
        raise ControlError("找不到变更，请重新查看 /diff。")
    return "\n".join(lines)

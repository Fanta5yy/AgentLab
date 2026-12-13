"""Web 命令目录和分流。只有明确要求调用模型的工作流才走持久消息路径。"""

from __future__ import annotations

import secrets
from time import monotonic
from typing import TYPE_CHECKING

from agentlab_server.execution import Choices, ControlError, Review, Workflows
from agentlab_server.turns import TurnRequest

from . import repository as repo
from .models import ChatError, Command
from .projection import quoted_input

if TYPE_CHECKING:
    from .service import ChatService

BUILTINS = {
    "help": "浏览命令、别名和使用限制",
    "status": "查看当前模型、权限和执行状态",
    "clear": "开始新对话，保留旧记录",
    "resume": "选择并恢复本工作区的私聊",
    "rename": "重命名当前对话 · /rename 标题",
    "model": "查看或选择当前连接中的模型",
    "effort": "查看或设置本对话推理强度",
    "context": "查看上下文余量和压缩阈值",
    "compact": "压缩上下文（可能计费）或用 list、show 查看",
    "plan": "进入计划模式 · /plan show 查看计划",
    "goal": "设置目标并执行一轮 · run 手动继续 · clear 清除",
    "stop": "停止当前轮次",
    "steer": "在当前轮下一次模型调用前补充指令",
    "btw": "临时问模型，不使用工具、不写入历史",
    "diff": "查看 Git 与本对话的变更 · /diff T1 查看详情",
    "undo": "预览并撤销文件事务 · /undo [ID]",
    "rewind": "列出检查点，确认后恢复文件，保留对话",
    "recovery": "检查阻塞事务，确认后保留工作区",
    "tasks": "查看本对话任务",
    "skills": "列出工作流 · /skills reload 重新加载",
    "init": "让模型创建或更新 AGENTS.md",
    "memory": "查看项目 AGENTS.md",
    "cost": "查看已记录的用量",
    "export": "下载当前对话的 Markdown 文件",
    "config": "查看托管配置",
    "doctor": "检查本地连接配置与文件事务",
    "providers": "查看当前连接状态，凭据在终端管理",
    "permissions": "查看权限和规则统计",
    "sandbox": "查看 Shell 沙箱策略",
    "bashes": "查看 Shell 作业状态",
    "agents": "查看角色定义，后台派发已关闭",
    "mcp": "查看托管模式的 MCP 状态",
    "theme": "切换网页主题 · /theme light 或 dark",
    "vim": "输入框 Vim 模式 · /vim on 或 off",
    "exit": "离开当前网页，服务继续运行",
}
ALIASES = {"reset": "clear", "new": "clear", "continue": "resume", "settings": "config",
           "allowed-tools": "permissions"}
RESTRICTED = {
    "subtask": "/subtask 需要独立终端的后台子任务。",
    "parallel": "/parallel 需要独立终端的后台并行研究。",
}
PLANNED = {"hooks", "statusline", "add-dir", "files", "plugin"}
RESERVED = set(BUILTINS) | set(ALIASES) | set(RESTRICTED) | PLANNED
READ_ONLY = {"status", "config", "doctor", "providers", "permissions", "context", "sandbox",
             "tasks", "bashes", "agents", "mcp", "memory"}


def parse(text):
    parts = text.strip()[1:].split(maxsplit=1)
    token = parts[0].lower() if parts else "help"
    return ALIASES.get(token, token), parts[1] if len(parts) > 1 else ""


def invalid(detail="未知命令。用 /help 查看，用 // 开头发送字面斜杠。"):
    return ChatError(422, "invalid_command", detail)


def busy():
    return ChatError(409, "thread_busy", "请等待当前执行结束或先停止执行。")


class Commands:
    def __init__(self, chat: ChatService):
        self.chat = chat
        self._workflows = None
        self.pending = None
        self.asking = False

    @property
    def workflows(self):
        if self._workflows is None:
            self._workflows = Workflows(self.chat.config.workspace, RESERVED)
        return self._workflows

    def menu(self):
        rows = [dict(name=k, description=v, kind="builtin", aliases=[a for a, b in ALIASES.items() if b == k])
                for k, v in BUILTINS.items()]
        for name, desc in self.workflows.descriptions().items():
            if self.chat.view.clean(name) == name:
                rows.append(dict(name=name, description=self.chat.view.clean(desc)[:160], kind="skill", aliases=[]))
        return rows

    async def request(self, text, excerpt, message_id):
        value = text.strip()
        if not value.startswith("/") or value.startswith("//") or "/" in value.split(maxsplit=1)[0][1:]:
            literal = value[1:] if value.startswith("//") else text
            return TurnRequest(literal, quoted_input(literal, excerpt), message_id)
        if excerpt is not None:
            raise invalid("请取消引用后再执行命令。")
        name, arg = parse(value)
        if name == "goal" and arg and arg != "clear":
            if arg == "run":
                objective = await self.chat.db.run(repo.goal, self.chat.thread_id)
                if not objective:
                    raise invalid("请先用 /goal 设置目标。")
            else:
                objective = arg
                if self.chat.view.clean(arg) != arg:
                    raise invalid("目标含有需要隐藏的内容，请移除敏感信息。")
            return TurnRequest(value, f"请推进以下目标，汇报完成情况和剩余问题。\n{objective}", message_id)
        if name == "init" and not arg:
            return TurnRequest(value, "Create or update AGENTS.md with concise project instructions for future coding agents.", message_id)
        if name == "compact" and arg != "list" and not (arg == "show" or arg.startswith("show ")):
            return TurnRequest(value, source_message_id=message_id, compact_focus=arg)
        if name not in RESERVED and name in self.workflows.skills:
            return self.workflows.request(name, arg, text, message_id)
        raise invalid("请通过命令菜单操作。" if name in RESERVED else "未知命令。请用 /help 查看可用命令。")

    async def run(self, thread_id: str, body: Command):
        try:
            return await self._run(thread_id, body)
        except ControlError as exc:
            raise invalid(str(exc)) from None
        except (ValueError, OSError, RuntimeError, KeyError):
            raise ChatError(409, "command_failed", "命令未完成，请检查当前配置、权限或文件版本。") from None

    async def _run(self, thread_id: str, body: Command):
        c = self.chat
        name, arg = parse(body.text)
        if "\x00" in body.text or name not in BUILTINS:
            raise invalid(RESTRICTED.get(name, "该命令尚未实现。" if name in PLANNED else "未知命令，请用 /help 查看。"))
        if body.confirmation is not None and name not in {"undo", "rewind", "recovery"}:
            raise invalid("该命令不接受确认标识。")
        async with c.flow.lock:
            c.check(thread_id)
            active = c.flow.active
            if name == "help":
                lines = ["/ 或 Tab 选择命令，Enter 执行。// 开头按原文发送一个斜杠。"]
                for item in self.menu():
                    lines.append("、".join("/" + k for k in [item["name"], *item["aliases"]]) + "  " + item["description"])
                return dict(text="\n".join(lines + ["", *RESTRICTED.values(), "尚未实现  " + " ".join("/" + k for k in sorted(PLANNED))]))
            if name == "skills" and arg in {"", "reload"}:
                if arg:
                    self._workflows = None
                menu = self.menu()
                return dict(text="\n".join("/" + i["name"] + "  " + i["description"] for i in menu
                                           if i["kind"] == "skill") or "没有可用工作流。", commands=menu)
            if name == "goal":
                if arg == "clear":
                    if active or self.asking:
                        raise busy()
                    await c.db.run(repo.clear_goal, thread_id)
                    return dict(text="已清除当前目标。")
                if arg:
                    raise invalid("通过消息提交 /goal 目标，每次只执行一轮。")
                goal = await c.db.run(repo.goal, thread_id)
                return dict(text=(goal or "尚未设置目标。") + "\n/goal 目标 执行一轮，/goal run 手动继续，不会自动续跑。")
            if name == "cost" and not arg:
                totals, unknown = await c.db.run(repo.usage, thread_id)
                return dict(text=(f"已结束轮次 · 输入 {totals['input_tokens']:,} / 输出 {totals['output_tokens']:,} tokens\n"
                                  f"模型调用 {totals['model_calls']}  ·  工具 {totals['tool_steps']}  ·  用量不完整 {unknown} 轮\n"
                                  "不含临时提问，未核实单价，不估算金额。"))
            if name == "resume" and not arg:
                rows = await c.db.run(repo.recent, c.key)
                return dict(text="选择要恢复的对话" if rows else "暂无其他对话。",
                            threads=[dict(id=r["id"], label=r["label"], at=r["updated_at"]) for r in rows])
            if name == "steer":
                if not arg or not active or body.turn_id != active.handle.id or active.status != "running" or not (
                    c.session and c.session.steer(body.turn_id, arg)
                ):
                    raise invalid("请在执行中使用 /steer 补充内容。")
                return dict(text="已提交给当前轮，下一次模型调用前生效。")
            if name == "btw":
                if self.asking or not arg:
                    raise invalid("一次只能提交一个临时问题。用法为 /btw 问题。")
                session = await c.prepared()
                self.asking = True
            else:
                if (active or self.asking) and name not in READ_ONLY:
                    raise busy()
                if name in {"clear", "resume"}:
                    if name == "clear" and arg:
                        raise invalid("/clear 不接受参数。")
                    await c.switch(arg)
                    return dict(text="已切换对话。")
                if name == "rename":
                    title = c.view.clean(" ".join(arg.split()))
                    if not title or len(title) > 80:
                        raise invalid("请用 /rename 输入 1 至 80 个字符的标题。")
                    await c.db.run(repo.rename, thread_id, title)
                    c.title = title
                    c.hub.publish("thread.changed", threadId=thread_id)
                    return dict(text="已重命名为 " + title)
                if name == "compact" and not (arg in {"list", "show"} or arg.startswith("show ")):
                    raise invalid("请通过消息发送 /compact。")
                session = await c.prepared() if name == "context" else await c._session()
                result = await session.control(name, arg)
                if isinstance(result, Review):
                    return await self._review(session, body, name, result)
                if body.confirmation is not None:
                    raise ChatError(409, "review_expired", "待确认的操作已结束，请重新核对。")
                if isinstance(result, Choices):
                    return dict(text=c.view.clean(result.text),
                                choices=[v for v in result.values if c.view.clean(v) == v])
                if name == "status":
                    result += "\n执行  " + (active.status if active else "空闲")
                text = c.view.clean(result)
                return dict(text=text if len(text) <= 64000 else text[:64000] + "\n… 部分内容已省略")
        # 临时提问不持有聊天锁，主任务仍可停止或答复审批。
        try:
            return dict(text=c.view.clean(await session.side_question(arg))[:64000])
        finally:
            self.asking = False

    async def _review(self, session, body, name, result):
        c = self.chat
        if c.view.clean(result.preview) != result.preview:
            raise invalid("预览包含需要隐藏的内容，已取消操作。")
        key = (c.thread_id, body.text, result)
        if not body.confirmation:
            token = secrets.token_hex(16)
            self.pending = token, key, monotonic() + 60
            return dict(text=result.preview, confirmation=token)
        pending, self.pending = self.pending, None
        if not pending or pending[0] != body.confirmation or pending[1] != key or monotonic() >= pending[2]:
            raise ChatError(409, "review_expired", "预览已失效，请重新核对。")
        return dict(text=await session.apply_review(name, result))

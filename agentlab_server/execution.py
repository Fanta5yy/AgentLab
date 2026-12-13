"""平台唯一的 Harness 适配入口。只接受宿主已授权的本地工作区。"""

import asyncio
import logging
import math
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from agentlab.core.models import (
    AgentRunResult, ApprovalDecision, PlanDecision, PlanReviewResult, SandboxReviewDecision, StopReason,
)
from agentlab.extensions.skills import SkillCatalog
from agentlab.providers.base import LLMProvider
from agentlab.runtime import AgentLabRuntime, RuntimeMode
from agentlab.runtime.controls import Choices, ControlError, Review, apply_review, control
from agentlab.runtime.decisions import DecisionBroker, DecisionKind, DecisionRequest
from agentlab.security.models import PermissionMode
from agentlab.security.paths import resolve_workspace_path
from agentlab.storage.paths import StoragePaths
from agentlab.storage.transcript import TranscriptLockedError
from agentlab_server.decisions import DecisionPrompt, DecisionResponse, Question
from agentlab_server.events import TextDelta, ToolUpdate, TurnUsage
from agentlab_server.turns import TurnBusyError, TurnHandle, TurnRequest, TurnResult, TurnStatus

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ExecutionConfig:
    workspace: Path
    # None 表示无人处理交互。启用交互必须给出有限的等待时间。
    decision_timeout: float | None = None

    def __post_init__(self) -> None:
        root = self.workspace.resolve(strict=True)
        if not root.is_dir():
            raise NotADirectoryError(root)
        object.__setattr__(self, "workspace", root)
        timeout = self.decision_timeout
        if timeout is not None and (timeout <= 0 or not math.isfinite(timeout)):
            raise ValueError("decision_timeout must be positive and finite")


_STATUS = {
    StopReason.SUCCESS: TurnStatus.COMPLETED,
    StopReason.NEEDS_INPUT: TurnStatus.NEEDS_INPUT,
    StopReason.BLOCKED: TurnStatus.BLOCKED,
    StopReason.CANCELLED: TurnStatus.CANCELLED,
    StopReason.ERROR: TurnStatus.FAILED,
    **{reason: TurnStatus.PAUSED for reason in StopReason if reason.value.startswith("paused_")},
    StopReason.BUDGET_MEASUREMENT_UNAVAILABLE: TurnStatus.PAUSED,
    StopReason.PROVIDER_RETRY_EXHAUSTED: TurnStatus.PAUSED,
}


def _prompt(request: DecisionRequest) -> DecisionPrompt:
    data = request.payload
    args = data.get("arguments", {})
    questions = tuple(
        Question(q["question"], tuple(o["label"] for o in q["options"]), q.get("multiSelect", False))
        for q in data.get("questions", ())
    )
    # 仅供本机可信调用者核对具体操作。审批内容不能原样发到公开事件流。
    target = next((str(args[k]) for k in ("host", "file_path", "path", "url", "notebook_path") if args.get(k)), "")
    preview = data.get("markdown") or data.get("diff") or args.get("command") or args.get("content") or args.get("patch") or ""
    if "old_string" in args:
        preview = f'- {args["old_string"]}\n+ {args.get("new_string", "")}'
        if args.get("replace_all"):
            preview = "替换全部匹配项\n" + preview
    if data.get("unsandboxed_retry"):
        preview = "注意：此次重试将在沙箱外运行\n" + str(preview)
    if data.get("shell_domain_approval"):
        preview = "允许本次命令访问上方域名\n" + str(preview)
    if "cell_id" in args:
        target = f'{target}#{args["cell_id"]}'
        preview = args.get("new_source", args.get("newSource", ""))
    return DecisionPrompt(request.id, request.kind.value, data.get("tool_name", ""), target, str(preview), questions)


class _TurnExecution:
    """每轮独享事件接收器和决策队列。迟到回调即使仍被引用，也只能访问原执行。"""

    def __init__(self, runtime: AgentLabRuntime, handle: TurnHandle, timeout: float | None):
        self.runtime = runtime
        self.handle = handle
        self.run_ids: list[str] = []
        self.broker = DecisionBroker(self._on_decision, timeout=timeout or 0)
        self.usage = TurnUsage()
        self._outcome = ""

    def _on_decision(self, request: DecisionRequest | None) -> None:
        self.handle._decision_changed(_prompt(request) if request else None, self._outcome)
        self._outcome = ""

    async def respond(self, request_id: str, response: DecisionResponse) -> bool:
        request = self.broker.current
        if not request or request.id != request_id:
            return False
        approved = response.action == "approve"
        if response.action != "answer" and response.answers:
            return False
        if request.kind == DecisionKind.QUESTION:
            if approved:
                return False
            reply = {"cancelled": True}
            if response.action == "answer":
                questions = request.payload["questions"]
                if len(response.answers) != len(questions):
                    return False
                answers = []
                for q, answer in zip(questions, response.answers, strict=True):
                    labels = {o["label"] for o in q["options"]}
                    if isinstance(answer, str):
                        if not answer.strip():
                            return False
                        selected = [answer] if answer in labels else []
                    else:
                        if not q["multiSelect"] or not answer:
                            return False
                        if len(set(answer)) != len(answer) or not labels.issuperset(answer):
                            return False
                        selected = list(answer)
                        answer = ", ".join(selected)
                    answers.append({"question": q["question"], "answer": answer, "selected": selected})
                reply = {"questions": answers}
        elif response.action == "answer":
            return False
        elif request.kind == DecisionKind.APPROVAL:
            reply = ApprovalDecision.approve() if approved else ApprovalDecision.deny()
        elif request.kind == DecisionKind.PLAN_REVIEW:
            reply = PlanReviewResult(PlanDecision.APPROVE_DEFAULT if approved else PlanDecision.CANCEL)
        elif request.kind == DecisionKind.SANDBOX_REVIEW:
            reply = SandboxReviewDecision(approved=approved)
        else:
            return False
        self._outcome = {"approve": "approved", "answer": "answered", "deny": "denied"}[response.action]
        try:
            return await self.broker.resolve(request_id, reply)
        finally:
            self._outcome = ""

    async def receive(self, event: str, data: dict) -> None:
        if self.handle.done or data.get("turn_id", self.handle.id) != self.handle.id:
            return
        run_id = data.get("run_id")
        if event == "run_started" and run_id and data.get("turn_id") == self.handle.id:
            self.run_ids.append(run_id)
        if run_id not in self.run_ids:
            return
        publish = self.handle._stream.publish
        if event == "assistant_delta":
            item_id = f'{run_id}:model:{data["model_call"]}'
            publish("content.delta", TextDelta(item_id, data["delta"]), run_id=run_id)
        elif event == "assistant_progress":
            publish("content.discarded", run_id=run_id)
        elif event in {"tool_requested", "tool_started", "tool_finished"}:
            update = ToolUpdate(data["tool_call_id"], data["name"], data.get("status", ""))
            publish(event.replace("_", "."), update, run_id=run_id)
        elif event == "context_compacted":
            publish("context.compacted", run_id=run_id)
        elif event == "run_cancelled":
            usage = data.get("usage", {})
            self.usage = TurnUsage(
                usage.get("input_tokens", 0), usage.get("output_tokens", 0), usage.get("cost_usd", 0.0),
                False, data["model_calls"], data["tool_steps"], data["verifications"],
            )

    def _result(self, result: AgentRunResult) -> TurnResult:
        usage = result.usage
        status = _STATUS[result.stop_reason]
        failed = status == TurnStatus.FAILED
        return TurnResult(
            self.handle.id, self.handle.session_id, status, result.stop_reason.value,
            "" if failed else result.final_text, result.run_ids,
            TurnUsage(usage.input_tokens, usage.output_tokens, usage.cost_usd, usage.usage_known,
                      result.model_calls, result.tool_steps, result.verifications),
            "execution_failed" if failed else None,
        )

    async def _execute(self, request: TurnRequest) -> TurnResult:
        self.runtime.set_event_sink(self.receive)
        self.runtime.set_decision_handlers(
            approve=self.broker.approve_tool,
            request_user_input=self.broker.request_user_input,
            review_plan=self.broker.review_plan,
            review_sandbox=self.broker.review_sandbox,
        )
        metadata = {"turn_id": self.handle.id, "source": "hosted"}
        if request.source_message_id:
            metadata["source_message_id"] = request.source_message_id
        try:
            if request.compact_focus is not None:
                event = await self.runtime.compact(request.compact_focus)
                data = event.payload
                summary = f"上下文已压缩，{data['before_tokens']:,} → {data['after_tokens']:,} tokens。"
                stats = data.get("compaction_usage") or {}
                usage = TurnUsage(stats.get("input_tokens", 0), stats.get("output_tokens", 0),
                                  stats.get("cost_usd", 0), stats.get("usage_known", False), model_calls=1)
                return TurnResult(self.handle.id, self.handle.session_id, TurnStatus.COMPLETED, "success",
                                  summary, (data["run_id"],), usage)
            raw = await self.runtime.run_prompt(request.text, request.model_text, message_metadata=metadata,
                                                tool_allowlist=request.tool_allowlist)
            return self._result(raw)
        finally:
            await self.broker.cancel_all()

    async def run(self, request: TurnRequest) -> None:
        handle = self.handle
        try:
            handle._begin()
            result = await self._execute(request)
        except asyncio.CancelledError:
            result = TurnResult(handle.id, handle.session_id, TurnStatus.CANCELLED, "cancelled",
                                "", tuple(self.run_ids), self.usage)
        except Exception as exc:
            # 原始异常可能包含凭据、模型输出或工作区路径。
            logger.warning("Turn %s failed (%s)", handle.id, type(exc).__name__)
            result = TurnResult(handle.id, handle.session_id, TurnStatus.FAILED, "error",
                                "", tuple(self.run_ids), self.usage, "execution_failed")
        handle._finish(result)


def platform_path(workspace: Path) -> Path:
    paths = StoragePaths(workspace)
    return paths.root / "platform" / paths.project_key / "chat.sqlite3"


class ProviderUnavailable(RuntimeError):
    pass


class RecoveryRequired(RuntimeError):
    pass


class Workflows:
    """服务端发现、渲染工作流。允许工具列表只能进一步收窄托管策略。"""

    def __init__(self, workspace: Path, reserved: set[str]):
        try:
            resolve_workspace_path(workspace, ".agentlab/skills")
        except (OSError, RuntimeError, ValueError):
            self.skills = {}
            return
        catalog = SkillCatalog.load(workspace, builtin_names=reserved)
        self.skills = {k: v for k, v in catalog.skills.items() if re.fullmatch(r"[\w:-]+", k)}

    def descriptions(self):
        return {k: v.frontmatter.description for k, v in self.skills.items()}

    def request(self, name: str, args: str, text: str, source: str):
        skill = self.skills[name]
        try:
            prompt = skill.render(args)
            if not prompt:
                raise ValueError()
            return TurnRequest(text, "Follow this user-invoked AgentLab workflow.\n\n" + prompt, source,
                               tool_allowlist=skill.tool_allowlist)
        except ValueError:
            raise ControlError("工作流参数或工具限制无效。") from None


class ExecutionSession:
    def __init__(self, runtime: AgentLabRuntime, config: ExecutionConfig):
        self._runtime = runtime
        self._config = config
        self._active: TurnHandle | None = None
        self._closing: asyncio.Task[None] | None = None

    @property
    def session_id(self) -> str:
        return self._runtime.session_id

    @property
    def busy(self) -> bool:
        return self._active is not None and not self._active.done

    def prepare(self) -> None:
        if self._runtime.recovery_required_transactions():
            raise RecoveryRequired()
        try:
            self._runtime.ensure_agent()
        except RuntimeError:
            if self._runtime.provider is None:
                raise ProviderUnavailable() from None
            raise

    async def control(self, name: str, arg: str):
        return await control(self._runtime, name, arg)

    async def apply_review(self, name: str, review: Review):
        return await apply_review(self._runtime, name, review)

    @property
    def needs_recovery(self) -> bool:
        return bool(self._runtime.recovery_required_transactions())

    def steer(self, turn_id: str, text: str) -> bool:
        return bool(self.busy and self._active.id == turn_id and self._runtime.active_run_id
                    and not self._runtime.active_run_id.startswith("compact-") and self._runtime.request_steer(text))

    async def side_question(self, question: str) -> str:
        answer = []
        async with asyncio.timeout(60):
            async for event in self._runtime.stream_side_question(question):
                if event.type == "error":
                    raise ControlError("临时提问失败，请检查模型连接。")
                if event.type == "delta":
                    answer.append(event.content)
        return "".join(answer) or "没有文本回复。"

    def recover_turn_result(self, turn_id: str) -> TurnResult | None:
        """只采信本轮已持久化的终态。assistant 消息可能只是验证前的候选。"""
        for entry in reversed(self._runtime.store.reader.logical_entries(repair=True)):
            data = entry.payload
            if data.get("turn_id") != turn_id:
                continue
            if entry.type in {"run_finished", "run_paused"}:
                reason = StopReason(data["stop_reason"])
            elif entry.type == "session_metadata" and data.get("kind") == "runtime_event" and (
                data.get("event") in {"run_cancelled", "run_failed"}
            ):
                reason = StopReason.CANCELLED if data["event"] == "run_cancelled" else StopReason.ERROR
            else:
                continue
            usage = data.get("usage") or {}
            return TurnResult(
                turn_id, self.session_id, _STATUS[reason], reason.value,
                data.get("final_text", "") if reason not in {StopReason.ERROR, StopReason.CANCELLED} else "",
                (data["run_id"],), TurnUsage(
                    usage.get("input_tokens", 0), usage.get("output_tokens", 0), usage.get("cost_usd", 0),
                    usage.get("usage_known", False), data.get("model_calls", 0), data.get("tool_steps", 0),
                    data.get("verifications", 0),
                ),
            )
        return None

    async def start_turn(self, request: TurnRequest, *, turn_id: str | None = None) -> TurnHandle:
        if self._closing is not None:
            raise RuntimeError("Session closed")
        if self.busy:
            raise TurnBusyError("A turn is already running")
        # 占用与创建 Task 之间没有 await，包括启动阶段也拒绝第二轮。
        handle = TurnHandle(self.session_id, turn_id=turn_id)
        self._active = handle
        execution = _TurnExecution(self._runtime, handle, self._config.decision_timeout)
        handle._start(execution.run(request), self._runtime.request_cancel, execution.respond)
        return handle

    async def close(self) -> None:
        if self._closing is None:
            self._closing = asyncio.create_task(self._release())
        await asyncio.shield(self._closing)

    async def _release(self) -> None:
        try:
            if self._active:
                await self._active.cancel()
        finally:
            await self._runtime.close()


class ExecutionHost:
    """一个服务生命周期持有一个工作区，按需打开一个活动会话。"""

    def __init__(self):
        self._workspace: Path | None = None
        self._session: ExecutionSession | None = None
        self._closed = False

    @asynccontextmanager
    async def open_session(
        self, config: ExecutionConfig, *, resume_session: str | None = None, provider: LLMProvider | None = None,
    ) -> AsyncIterator[ExecutionSession]:
        if self._closed:
            raise RuntimeError("Host closed")
        if self._session is not None:
            raise TurnBusyError("Close the current session first")
        if self._workspace is not None and self._workspace != config.workspace:
            raise PermissionError("Workspace differs from the host binding")
        if config.workspace.resolve(strict=True) != config.workspace or not config.workspace.is_dir():
            raise PermissionError("Workspace changed")
        if resume_session is not None and not resume_session.strip():
            raise ValueError("Missing session id")
        try:
            runtime = AgentLabRuntime(
                cwd=config.workspace, mode=RuntimeMode.HOSTED, resume_session=resume_session,
                permission_mode=PermissionMode.DEFAULT, provider=provider,
            )
        except TranscriptLockedError as exc:
            raise TurnBusyError("Session is already open") from exc
        self._workspace = config.workspace
        session = self._session = ExecutionSession(runtime, config)
        try:
            yield session
        finally:
            try:
                await session.close()
            finally:
                self._session = None

    async def close(self) -> None:
        self._closed = True
        if self._session:
            await self._session.close()


@asynccontextmanager
async def open_session(
    config: ExecutionConfig, *, resume_session: str | None = None, provider: LLMProvider | None = None,
) -> AsyncIterator[ExecutionSession]:
    """单独使用时由上下文管理器持有宿主。服务内使用 lifespan 的 ExecutionHost。"""
    async with ExecutionHost().open_session(config, resume_session=resume_session, provider=provider) as session:
        yield session

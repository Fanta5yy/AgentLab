# 平台怎样托管一次执行

[总体架构](architecture.md) · [单会话 Harness](harness.md) · [开发与验证](development.md)

Phase 1 解决一个问题。平台交给 Harness 一条输入，能否拿到这一次执行的进度和结果，并且明确下一轮由谁发起？这一层只供同一进程里的可信 Python 代码调用。浏览器通过[私聊服务](chat.md)使用筛选后的消息和事件。

## 从一个例子开始

在已获授权的项目根目录运行以下 Python 代码。沿用本地模型配置，调用真实模型可能计费，工具仍按权限策略访问工作区。只想验证系统行为时，运行文末的模拟模型测试。

```python
import asyncio
from pathlib import Path

from agentlab_server.events import EventsExpired, TextDelta
from agentlab_server.execution import ExecutionConfig, open_session
from agentlab_server.turns import TurnRequest


async def main():
    config = ExecutionConfig(workspace=Path.cwd())
    async with open_session(config) as session:
        handle = await session.start_turn(TurnRequest("只读查看 README，概括启动步骤"))
        try:
            async for event in handle.events():
                if isinstance(event.payload, TextDelta):
                    print(event.payload.delta, end="", flush=True)
        except EventsExpired:
            print("进度流已失效，改读最终结果")
        result = await handle.wait()
        print(result.session_id, result.status, result.stop_reason)
        print(result.final_text)


asyncio.run(main())
```

再次运行默认创建新会话。若要接着上次的上下文工作，显式传入 `open_session(config, resume_session=已保存的会话ID)`，进入后再提交新的 `TurnRequest`。只打开会话不会调用模型。没有凭据时，首次执行会失败，调用方读取 `result.error`。不要把异常原文发给浏览器。

## 谁持有状态

| 对象 | 拥有的状态与有效期 |
| --- | --- |
| [ExecutionHost](../agentlab_server/execution.py) | 服务的 lifespan 创建，第一次成功打开时绑定已解析的本地目录。一次只持有一个活动会话。服务退出会关闭它。脚本入口 `open_session` 每次使用独立宿主 |
| ExecutionSession | 持有一个托管模式的 AgentLabRuntime。连续多轮共享工作区、执行历史与已加载的运行时配置。关闭后不能再提交 |
| [TurnHandle](../agentlab_server/turns.py) | 每条被接受的输入对应一个句柄，持有本轮的 ID、任务、状态、待处理交互、事件流和结果。下一轮使用新句柄 |
| [SessionRuntime](../agentlab/session/session.py) | 持有 transcript 写锁和恢复视图。即使另一个宿主也知道 session ID，同时打开相同记录仍会失败 |

服务内部从 lifespan 的 `execution` 取得宿主，用 `host.open_session(config)`。不要给每次请求新建宿主来绕开绑定。工作区必须由宿主事先授权，路径存在和规范化检查只能发现无效目录或路径变化。进程内调用共享操作系统用户和工作区文件，没有跨用户隔离。两个独立宿主打开不同会话时也没有全局工作区互斥。

`session_id` 用于恢复历史，`turn_id` 关联一次输入，`run_ids` 关联 Harness 执行账本。一次 run 可以调用多次模型、重试、压缩上下文、执行工具或验证结果。`TurnRequest.text` 是展示文本，可用 `model_text` 单独提供模型输入。`source_message_id` 可选，和 turn ID 一起写入用户消息元数据，只用于追踪来源，不提供投递去重。

[平台命令](../agentlab_server/chat/commands.py)将工作流和主动压缩转成单轮请求。`tool_allowlist` 只能进一步限制工具，`compact_focus` 为字符串时执行压缩，空字符串表示没有指定重点。网页目标仅记录当前线程的目标消息 ID，每次推进都要显式发送。其他会话操作通过 `ExecutionSession` 调用[托管控制](../agentlab/runtime/controls.py)。临时提问不使用工具，补充指令在平台检查轮次后还按运行 ID 过滤，取消时未消费的指令不会污染下一轮。

## 谁能发起下一轮

```text
ExecutionSession.start_turn
  → TurnHandle + 独立 asyncio 任务
  → AgentLabRuntime.run_prompt
  → execute_agent_turn → CodingAgent.run → 模型 / 工具 / 验证
  → TurnResult → handle.wait()
```

[运行策略](../agentlab/runtime/policy.py)在创建运行时时确定。默认 `STANDALONE` 供 CLI、TUI 和直接调用运行时的脚本使用，保留 Goal 续跑、TaskScheduler、输入排队和后台结果唤醒。`HOSTED` 只允许宿主显式发起下一轮。Task 仍可以记录进度，不会自行领取和派发。两种模式沿用相同的[单轮预算和执行循环](../agentlab/runtime/execution.py)。

托管首版收起 Agent、团队通信、候选合入、后台 Shell 作业与 MCP，避免子代理角色或外部服务延长执行生命周期。Bash 仅前台运行，超时不转后台。工具声明和执行入口都做限制。Web 服务没有直接执行 Shell 的路由。

托管会话和独立终端都由 Harness 调用 [DeepSeek 网页工具](configuration.md#网页搜索与抓取)。托管时使用当前工作区启动时的环境快照作为凭据回退。平台不接收浏览器提供的搜索连接、密钥或权限，也不需要开启 MCP。

## 处理一次输入

`start_turn` 接受宿主预分配的 `turn_id`，省略时自动生成。只有平台可以分配 ID。它在创建任务前占用会话。启动、执行、等审批、取消期间再次提交都会抛 `TurnBusyError`，不排队、不自动重试。启动失败与模型执行失败都可以通过已返回的句柄读取结果。

| 状态 | 调用方应怎样处理 |
| --- | --- |
| `starting` / `running` | 可消费事件、等待或主动取消 |
| `waiting_decision` | 仍是原来那次执行，向同一个句柄答复当前请求 |
| `cancelling` | 等待执行退出与清理结束，尚不能开始下一轮 |
| `completed` | 执行成功，读取 `final_text` |
| `paused` | 预算、无进展、测量不可用、重试耗尽等导致暂停。保留具体 `stop_reason`，不自动重放 |
| `needs_input` / `blocked` | 本轮已结束。补足信息或解除阻塞后显式开始新一轮 |
| `cancelled` / `failed` | 本轮取消或失败。失败只返回通用错误码 `execution_failed`，不把内部报错当回复 |

从 `completed` 起的六种状态都是终态。多次 `await handle.wait()` 返回同一个结果，取消其中一个等待者不会停止执行。显式 `await handle.cancel()` 才会发出停止请求并等待本轮结束。启动前取消不会发模型请求，重复取消以及旧句柄取消都不会影响新一轮。停止只阻止后续工作，已完成的文件写入不会自动撤销。

## 实时事件和交互

[TurnStream](../agentlab_server/events.py) 每轮支持一名消费者，从 1 递增编号。常见顺序是 `turn.started`、`content.delta`、`tool.requested`、`decision.requested`、`decision.resolved`、`tool.started`、`tool.finished`、`usage.updated`、一个 `turn.<终态>`。工具前的临时说明结束时产生 `content.discarded`，压缩时还有 `context.compacted`。取消可能发生在启动之前或工具执行中，消费者应以整轮终态结束显示。

- 文本用 run ID 和模型调用序号区分。同一段内连续、尚未消费的文本可合并至 4096 字符。一次任务可能先解释计划再给出最终答案，持久化回复应以 `TurnResult.final_text` 为准。
- 工具开始事件在实际派发前发出，被拒绝的操作没有开始事件。并行读取的结果按请求顺序交付。工具事件只提供调用 ID、名称和状态。
- 队列最多积压 256 条事件。超限时丢弃积压，迭代抛出 `EventsExpired`，执行继续。用 `pending_decision` 查询当前交互，用 `wait()` 取最终结果。流没有重放能力。取消时用量可能不完整，检查 `usage_known`。
- 这些是进程内事件。模型文本、审批目标和变更预览可能含敏感信息，不能直接转发给 SSE 或当作公开聊天记录。

默认 `decision_timeout=None` 表示无人值守。遇到**需要询问**的操作立即拒绝或取消，原本权限规则允许的操作仍可执行。需要交互时配置有限正秒数，例如 `ExecutionConfig(Path.cwd(), decision_timeout=60)`，同时消费事件。等待时间从入队开始，包含排队时间。以下片段放在事件循环内。

```python
from agentlab_server.decisions import DecisionResponse

if event.kind == "decision.requested":
    prompt = handle.pending_decision
    if prompt and prompt.id == event.payload.id:
        accepted = await handle.respond(prompt.id, DecisionResponse(action="deny"))
```

`accepted` 表示答复是否被当前请求接收。工具、计划和候选变更复核支持 `approve` 或 `deny`，计划批准后回到默认权限。候选合入工具在本阶段关闭。提问用 `answer` 和按问题顺序排列的非空 `answers`，每题可提交一个字符串，多选题还可用选项标签组成的元组，例如 `answers=(("A", "B"),)`。也可以拒答。`decision.resolved` 通过 `outcome` 区分批准、拒绝、已答、超时和取消。批准只对当前操作生效，不能记住永久规则或授予项目信任。超时、取消、错误 ID、过期或重复答复都不能复活原请求。文件在等待期间被外部改动，批准后仍须通过原有版本校验。计划审批也会比对预览的标识和内容摘要，内容有变则保留计划模式，要求重新审阅。

## 配置、恢复和关闭

- 托管使用默认权限或恢复未结束的 Plan，拒绝接管活动 Goal。凭据读取顺序见[配置](configuration.md)。托管会话读取独立的环境快照，工作区的 dotenv 不写入进程环境。
- 沿用 Session v11，记录位于 `~/.agentlab/hosted/projects/<project-key>/<session-id>.jsonl`，计划和任务也在 hosted 下。终端使用原目录。两个入口不自动互相恢复。仅中断且缺少持久结果的工具调用会补记中断，避免下一轮把旧调用当作待执行工作。
- 关闭会话先取消活动轮，再停止运行时资源，最后释放 transcript 写锁。运行时创建的模型客户端由运行时关闭，注入的 provider 由注入方关闭。重复关闭共享清理任务。中途某项清理失败仍尝试释放其余资源。

## 复现

```bash
uv run --extra dev --extra server pytest tests/runtime/test_hosted.py tests/server tests/test_architecture.py -q
```

[托管策略测试](../tests/runtime/test_hosted.py)检查调度、环境、实际工具开始顺序和异常清理。[执行测试](../tests/server/test_execution.py)用临时工作区和模拟模型走真实执行循环，覆盖跨轮对话、文件变更、答复超时、取消、重试耗尽、慢消费者和恢复。[服务测试](../tests/server/test_server_api.py)覆盖服务退出与原只读接口。[私聊接口测试](../tests/server/test_chat.py)覆盖双写中断、跨轮对账、审批过期与连接断开。自动测试使用模拟模型，未覆盖多人身份或多进程任务派发。

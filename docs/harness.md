# 单会话执行与工具

本篇说明 `agentlab/` 中已有的能力。终端操作见[命令参考](cli.md)，连接和审批见[配置与权限](configuration.md)。Web 平台与运行时的关系见[总体架构](architecture.md)。

## 两种运行方式

以下命令和功能说明默认针对独立模式。直接构造 `AgentLabRuntime` 时保留终端的 Goal、任务调度和后台通知。平台从[托管会话](execution.md)进入，显式选择 `RuntimeMode.HOSTED`。两种模式都通过 [execute_agent_turn](../agentlab/runtime/execution.py) 执行，托管模式只接受显式输入，关闭子代理、后台作业和 MCP，独立存储会话。

审批、提问、计划与候选变更复核共用 [DecisionBroker](../agentlab/runtime/decisions.py)。工具请求在权限判定时发出，`tool_started` 在实际派发前发出，拒绝的请求不会伪造开始事件。同批只读操作出错会收回其余并行任务，结果按请求顺序记录。

## 项目结构

建议先读一次请求的主线，再按需进入工具、权限和会话实现。这里有三个生命周期不同的对象。

| 对象 | 管什么 | 从哪里读起 |
| --- | --- | --- |
| `AgentLabRuntime` | 一个工作区、一个活动会话。接收输入、协调调度、切换会话、关闭资源 | [runtime/engine.py](../agentlab/runtime/engine.py) |
| `CodingAgent` | 持有执行依赖。每次 `run()` 进入主循环，直到回答、暂停、取消或异常 | [core/agent.py](../agentlab/core/agent.py) → [core/loop.py](../agentlab/core/loop.py) |
| `SessionRuntime` | 为一个会话组合存储，提供消息、计划、任务、变更和恢复视图 | [session/session.py](../agentlab/session/session.py) → [storage/transcript.py](../agentlab/storage/transcript.py) |

```text
agentlab/
  cli.py                  # 解析参数，选择会话，启动终端
  tui/                    # 输入、审批、命令和渲染
    handlers/             # 斜杠命令按会话、配置、上下文、作业和回滚分组
    reducers/  widgets/   # 更新界面状态、渲染控件
  runtime/                # 单会话入口、输入队列、后台通知、调度、Goal 续跑
  core/                   # 主循环、流式请求、工具批次、预算与停止判断
  context/                # 请求组装、提示词、压缩和压缩后恢复
  subagents/              # 角色定义、子循环、监督、交接与恢复
  tools/                  # 参数和执行契约、注册表、默认工具集、具体实现
    files/                # Read、搜索、编辑、补丁
  workspace/              # 文件快照、变更准备、差异预览和独立工作树
  security/               # 权限判定、规则、路径边界、自动审批和网络策略
  shell/                  # 命令分析、环境、沙盒、代理和后台进程
  session/                # 会话视图、账本、协作、压缩记录与回滚
  storage/                # JSONL、任务、计划、产物、事务和检查点的读写
  providers/              # 连接与凭据、模型目录、选择、工厂和协议实现
  config/  extensions/    # 默认值与环境变量、Skills 与 Hooks
  mcp/  web/              # 通用 MCP 客户端、DeepSeek 网页检索
  evals/                  # 确定性评测、SWE-bench 和历史评测
tests/                    # 含独立的 runtime/、tui/ 和架构约束测试
```

### 一条输入怎样变成回复

1. TUI 展开文件提及，提交 `PromptSubmission`。[调度代码](../agentlab/runtime/dispatch.py) 依次取出输入，后台子代理结束通知按 ID 合并。会话任务也要取得同一把执行锁。
2. 运行时创建本轮账本。`CodingAgent.run()` 按需组装上下文，请求模型。模型给出工具调用时，[工具批次](../agentlab/core/tool_batch.py) 协调准备、审批、执行和结果回填，具体操作交给 [ToolExecutor](../agentlab/core/tool_executor.py)。
3. 收到最终文本后，主循环按停止策略结束或继续。若活动目标还需检查，[Goal 逻辑](../agentlab/runtime/goals.py) 沿用本轮预算。下一次独立输入会创建新账本。
4. 会话层保存可恢复的事实。TUI 通过 [事件适配](../agentlab/tui/adapters.py) 和 [状态更新](../agentlab/tui/events.py) 显示进度。流式增量和排队草稿不会各自成为可恢复消息。

### 在 Python 中运行一次

```python
import asyncio
from pathlib import Path

from agentlab.runtime import AgentLabRuntime
from agentlab.security.models import PermissionMode


async def main():
    runtime = AgentLabRuntime(cwd=Path.cwd(), permission_mode=PermissionMode.DEFAULT)
    try:
        result = await runtime.run_prompt("阅读 README，总结项目入口。")
        print(result.final_text)
    finally:
        await runtime.close()


asyncio.run(main())
```

示例使用本机模型配置，会发起真实模型请求。需要人工确认的操作在未提供审批回调时默认拒绝。`run_prompt()` 等待本次结果，忙时抛出 `RuntimeBusyError`。需要排队时用 `await runtime.submit(submission)`，返回 `launched` 或 `queued` 只表示接收状态。队列保存在进程内，退出或换会话会清空。

每个运行时只管理一个活动会话。跨会话的生命周期归平台层，详见[总体架构](architecture.md)。

## 核心能力

- **全屏终端 UI**：基于 [Textual](https://github.com/Textualize/textual)，包含对话区、任务面板、子代理面板、输入队列、composer，支持 `@path` 引用文件、`!command` 直接跑 shell；连续读文件、搜索、列目录、Web 调研和前台命令会折叠成一行可展开的执行摘要，避免工具流淹没对话。
- **完整的工具集**：文件读写、精确编辑、原子多文件 patch、目录/正则/glob 搜索、shell 执行、Web 搜索与抓取、任务列表、MCP 工具调用等，见下方[工具列表](#工具列表)。
- **分层权限模型**：`default` / `acceptEdits` / `plan` / `auto` 四种模式，配合广泛本地只读、凭据读放开 + 控制路径（`.agentlab`/`.git`）写保护、精确外部写入授权、Shell Sandbox 和 SSRF 防护；权限判定全部集中在一个模块里，不散落在各个工具中。
- **Plan Mode**：先只读探索、写计划文件，经用户确认后再进入可写执行，避免代理边想边改。
- **Task / Goal 状态层**：Task 是带依赖、负责人、原子领取和租约的执行账本；当前会话会自动发现可以开始的任务，按依赖推进，失败后有限重试，并在 worker 崩溃或租约过期后回收。Goal 是跨多轮对话的完成条件，由无工具评估器和每用户输入最多 3 次续跑驱动。预算默认不限制普通交互；仅代码显式配置时暂停，Goal 不会因预算耗尽被标成失败。
- **Subagent（子代理）**：子代理就是负责一小块工作的代理，支持 `subagent_type`、`run_in_background`、`--agent`、恢复代次、嵌套/并发限制和输出安全扫描；写型 agent 在 checkpoint worktree 中运行，父侧通过 `/agents merge|discard` 显式处理改动。`/subtask` 可 fork 当前上下文；Teams 默认关闭。当前子代理仍运行在同一 Python 进程内，不是跨进程守护服务。
- **MCP 客户端**：可接入任意 MCP Server，工具会作为 `mcp__<server>__<tool>` 动态出现在工具列表里。
- **Session v11 持久化**：对话、Task、Plan、Artifact、Transaction、Checkpoint、Subagent、Fork、Team mailbox、Shell Job 和运行账本分层落盘；每个 turn 的 provider attempt、工具步骤、Goal 判断和暂停原因都是可回放事实。v4-v10 会话标记为 legacy，只允许查看、审计和导出，不再继续写入。
- **Bash 运行时**：独立的 sandbox runtime 统一编译有效策略；Tree-sitter 解析复合命令，macOS Seatbelt 限制文件和 socket，带 DNS pinning 的 loopback 代理做 hostname 审批，支持安全 Shell 环境、session cwd、后台 job、违规审计、超时转后台和完整输出 artifact。
- **编辑闭环**：主代理直接编辑真实工作区；已有文件必须先完整读取，审批与提交共享一份 mutation plan，并通过内容哈希 CAS、原子替换和可恢复 transaction 防止覆盖外部改动。
- **上下文管理**：上下文窗口仍是硬限制，普通运行预算则默认开放。达到有效窗口或 provider 报 context overflow 时调用无工具模型生成接管式摘要；compact、验证、Goal evaluator 和子代理都记录 provider retry/usage。摘要失败不使用本地兜底，连续三次自动失败会打开 circuit breaker。
- **Skills**：用一份 Markdown（`SKILL.md`）就能定义项目级或用户级的自定义斜杠工作流。

## 工具列表

代理可以调用的内置工具，全部使用 Pydantic 校验参数，并且必须经过 workspace 路径守卫和权限判定后才能执行：

| 工具 | 作用 |
|---|---|
| `Read(file_path, offset?, limit?, pages?)` / `Glob(pattern, path?)` / `Grep(pattern, path?, glob?, type?, output_mode?, head_limit?, offset?)` | 绝对路径文件读取、递归文件名发现和内容搜索；Read 默认读 2000 行并显示行号，>32MiB 文件用显式 offset/limit 流式分页、同一 range 未变时返回去重 stub、空文件/offset 越界给 system-reminder 提示、拦截 `/dev/zero` 等设备文件；Grep 基于 ripgrep，默认返回前 250 条并用 offset 翻页、`--hidden` 扫描隐藏文件（排除 VCS 与 `.agentlab` 目录）、dash 开头的 pattern 自动加 `-e`、`--max-columns 500` 防长行刷屏。文件或目录不存在时返回纠错（cwd 提示 + `Did you mean ...?` 相似文件/路径建议）；Glob 由 ripgrep 驱动，支持 `**/*.{js,ts}` 花括号展开和绝对路径 pattern，默认 newest-first |
| `Edit(file_path, old_string, new_string, replace_all?)` / `Write(file_path, content)` / `NotebookEdit(notebook_path, cell_id, new_source)` | 绝对路径编辑、完整写入和 Jupyter cell 修改；统一进入 transaction/rewind |
| `edit_file(file_path, old_string, new_string, replace_all=false)` | 基于完整读取凭证做精确文本替换（模型面已由 `Edit` 取代，仅历史重放保留，不对模型暴露） |
| `write_file(file_path, content)` | 创建文件，或基于完整读取凭证覆盖已有文件（模型面已由 `Write` 取代，仅历史重放保留，不对模型暴露） |
| `apply_patch` | 原子化的多文件 patch（模型可见） |
| `Bash(command, timeout?, description?, run_in_background?)` | 在 macOS Seatbelt 中执行 Bash 兼容命令；默认 timeout 为 120000 ms，前台超时后转后台，workspace 变化生成 transaction |
| `ShellJobRead(job_id, offset?, limit?)` / `ShellJobStop(job_id)` | 增量读取后台命令状态与完整输出，或终止整个进程组 |
| `web_search` / `web_fetch` | 使用 [DeepSeek 官方接口](configuration.md#网页搜索与抓取)查找来源、获取 Markdown 正文。与对话模型独立，默认免审批 |
| `Agent` / `SendMessage` / `TaskStop` / `TeamMessage` | 派发子代理、与后台子代理通信、按 id 终止后台子代理、向启用的 Team teammate 发严格校验 mailbox 消息；`apply_agent_candidate` 是 sandbox 审阅流程内部调用的工具，不会出现在模型可见的工具列表里 |
| `mcp_list_servers` / `mcp_list_tools` / `mcp_call_tool` | 发现与调用 MCP 工具；仅在至少配置了一个 MCP server 时对模型可见 |
| `AskUserQuestion(questions)` | 向用户提 1-4 个多选问题（每问 2-4 个选项，支持 multiSelect 与 label/description/preview），参数使用 `questions` 数组 |
| `EnterPlanMode` / `ExitPlanMode` | 进入/退出 Plan 模式 |
| `TaskCreate` / `TaskGet` / `TaskUpdate` / `TaskList` | 结构化任务列表的增删查改；支持依赖、owner、metadata merge 和删除引用清理 |
| `read_tool_result` / `read_artifact` | 读取历史工具结果或内容寻址的 artifact |

## Plan / Task / Goal / Teams

- **Plan Mode**：进入后代理只能只读探索，并把方案写入一个专属的 Plan 文件。用户批准后 Plan 封存为验收契约，退出 Plan Mode 后主 Agent 再根据方案显式创建 Task；Plan 不会自动生成任务或派发 worker。
- **Task List**：把长任务拆成带依赖、负责人和状态的执行账本。任务调度器会在当前会话中寻找没有未完成依赖的任务，领取后自动派发；任务失败会按次数和间隔有限重试，租约过期后可以重新领取。Task completed 仍需要主 Agent 根据 handoff、diff 和测试证据确认，不等于 Goal achieved。
- **Goal**：通过 `/goal <CONDITION>` 设置跨多轮对话的完成条件。普通 turn 结束或后台任务完成后，由无工具评估器判断 `met`、`not_yet` 或 `impossible`；`not_yet` 才会触发续跑。`GoalSupervisor` 已提供检查接口，但定时后台 check-in 还没有完全接入运行循环。
- **Subagent / Team**：主 Agent 可以显式派发前台或后台 Subagent，并通过共享 Task、负责人、消息和 AgentRunRecord 协作。设置 `AGENTLAB_ENABLE_TEAMS=1` 后，`TeamMessage` 才会启用 mailbox；当前不实现全局 `--tasks`、定时任务、跨会话调度、nested teams、跨进程 worker 或自动合并 worker 修改。

自定义 Subagent 使用 YAML frontmatter，例如放在项目 `.claude/agents/reviewer.md`：

```markdown
---
name: reviewer
description: Review a change and report risks
tools: [Read, Glob, Grep]
permissionMode: plan
model: inherit
maxTurns: 4
isolation: readonly
---
Return a structured handoff with evidence references.
```

profile 优先级为会话 `--agents` > 项目 `.claude/agents/**/*.md` > 用户 `~/.agentlab/agents/**/*.md`；旧 `.agentlab/agents` 只读并给出迁移诊断。Teams 默认关闭，可使用 `AGENTLAB_ENABLE_TEAMS=1` 或 `.agentlab/settings.json` 中的 `enableTeams: true` 开启。

Subagent 的生命周期记录包含 `run_generation`、`context_mode`、模型/权限快照、待处理消息和 worktree 引用；API 同时提供 `working`、`needs_input`、`stopped` 标签与旧 transcript 的 `running`、`waiting_permission`、`cancelled` 兼容值。Team mailbox 消息会在 lead 和 teammate 的下一次模型上下文构建前分别注入，并明确标记为不可信协调数据。

子代理上下文标注自身身份，协作状态列表只列出其他 worker，避免把自己的 transcript 当成外部证据。需要补查另一代理的完整记录时，用 `read_artifact` 读取精确 transcript 引用；`read_tool_result` 只读取工具输出 artifact。


主代理不再使用 Git worktree 作为编辑前提。非 Git、没有 `HEAD`、目标文件带未提交改动都可以正常编辑；安全性由读取凭证、CAS 和 transaction 保证。Git worktree 只保留给后台 coding subagent 生成候选改动，位置在用户 session 数据目录而非项目 `.agentlab/`。候选采纳时会重验启动基线，再通过主文件事务做原子提交、字节/mode 保留和失败回滚。

## Session 与上下文压缩

- 会话记录默认存放在用户目录 `~/.agentlab/`，与项目工作区里的 `.agentlab/`（仅存配置）是分开的两套体系。
- 每个「工作区 + 会话」对应一份 append-only 的 JSONL transcript，配合独立的 artifact、transaction、subagent、plan、task 存储分层落盘，即使中途崩溃也能从 transcript 确定性地重建状态，不依赖某个聚合快照。
- Session v11 的 `seq` 表示物理追加顺序，`parent_id` 表示当前逻辑分支。每个用户输入有一个 `turn_id`，自动 Goal continuation 使用子 `run_id`；`provider_attempt_*`、`tool_step_*`、`goal_evaluation` 与 `run_paused/finished/interrupted` 是运行账本事实，checkpoint 仅用于诊断。rewind 不删历史，废弃分支仍可审计。
- v11 恢复 transcript 和账本投影，但绝不自动执行崩溃前未完成的 run；用户再次输入“继续”会创建新 turn。v4-v10 transcript 只进入 legacy viewer，不做原地迁移。
- 每次模型响应完成还会写入 `model_completed` runtime event，持久化该次 provider 调用耗时；TUI 恢复后据此显示稳定的思考时长。早期 session 缺少该事件时不猜测时长，仍可按旧事件投影工具详情。
- v10 boundary 保存 `direction`、`initiation`、`cause`、source、前/后保留消息、composable `active_projection`、summary message、token/cache/media telemetry 与 restore warnings。full projection 只有 summary node，绝不隐式保留 tail。
- v4-v10 transcript 只进入 legacy viewer。writer、`--resume` 和 `--continue` 都不会把旧会话当成可执行 session，也不做双写或自动转换。
- 可能写 workspace 的 Bash 在执行前后快照整个 workspace，忽略 `.git`、`.agentlab`、虚拟环境、依赖目录和缓存。默认预算为 20000 个文件、单文件 16 MiB、总内容 256 MiB；超预算必须明确批准“无完整 rewind 运行”。
- 后台 Bash 保存启动快照，完成后生成 observed diff；如果期间出现其他 AgentLab transaction，则降级为 `non_rewindable_concurrent`，只做审计，不声称全部变化都属于该 job。
- 每条 Agent 用户消息都会创建 checkpoint；文件首次在该轮被修改前，before-state 会进入内容寻址 ArtifactStore，回合结束时冻结 end manifest。`/rewind` 的候选页显示最近六条历史消息和虚拟的 `(current)`，并展示该回合最终净 diff；有代码差异时提供 `Restore code and conversation`、`Restore conversation`、`Restore code`，无差异时只保留会话恢复，不显示灰色代码项。真正恢复代码才校验 workspace 外部漂移。恢复会话会回到该消息发送前，把原始输入放回 Composer 供编辑或重发，不自动执行，也不留下 rewind 状态行；代码恢复不改变 Composer。
- prompt history 独立存放在 `~/.agentlab/prompt-history/<project-key>.jsonl`，保存原始 prompt、shell 模式、session ID 和时间，不把 `@file` 展开的模型文本写入历史。连续相同且同模式的输入会合并，历史不自动裁剪；损坏行会被跳过。TUI 偏好和 Composer 键位覆盖位于 `~/.agentlab/tui.toml` 的 `[keybindings]` 表。
- Transaction 保存 before/after artifact、digest、diff、run/tool/checkpoint 关联。`/undo` 只撤销单次 transaction；`/diff` 将当前工作区的 `git diff HEAD` 与本会话各 run 的实际 transaction 分开审阅。Git 读能力（`status`、`diff`、`show`、`log`、`branch`、`rev-parse`、`ls-files`）可直接执行；`add` 和普通 `commit -m` 仍要审查并在 Seatbelt 中运行，重置、清理、切换分支、合并、变基、推送和配置修改必须人工处理或拒绝。
- journal 无法确认外部混合状态时会阻止后续写入；`/recovery` 只提供“保留当前 workspace”的安全解锁，不会静默覆盖文件。
- 工具调用会先持久化「即将执行」再真正执行；如果进程在执行途中崩溃，恢复时会把这类调用标记为 interrupted，不会自动重跑一遍。
- 上下文接近预算上限时直接执行无工具模型摘要 full compact；provider 报 overflow 时，先执行一次 full compact，再重试原请求一次。摘要请求自身最多尝试三轮：依次去除媒体内容、按完整 provider round 裁剪历史；三轮都失败才进入失败/熔断路径。压缩会追加 boundary，不改写或删除原始历史，`/compact` 可异步手动触发、列出 full 记录或查看完整 boundary metadata。工具输出在产生时已 spill 到 `artifacts/<64 位 SHA-256>` 才能用 `read_artifact`/`read_tool_result` 读回；普通文件 `Read` 被截断时应按 `next_offset` 分页或重新读取，不能假定存在 artifact。
- 可以用 `--resume <SESSION_ID>` 恢复指定会话，或用 `--continue` 恢复当前工作区最近一次更新的会话。

### 提示词组装

AgentLab 不再把所有规则堆进一个固定字符串。每次模型调用前，`PromptBuilder` 会按确定顺序组装五类上下文：稳定协作规则、根目录 `AGENTS.md`、当前权限与运行环境、Plan/Task/Subagent/MCP 状态，以及 compact 后仍需恢复的会话信息。

- 只有工作区根目录 `AGENTS.md` 会作为项目指令加载；`CLAUDE.md` 和 `.claude/settings.json` 不进入模型上下文。
- `AGENTS.md` 最多注入 64 KiB，超出部分会显示截断标记；模型可用 `Read` 搭配绝对路径按需分页读取（敏感文件仍受保护）。
- 工具、网页、MCP 和 shell 输出统一标记为数据，不能覆盖平台规则、当前用户请求或项目指令。
- 工具的使用方式跟随各自 schema 下发；权限、sandbox 和 workspace guard 仍是最终执行边界。

提示词契约的确定性回归可以单独运行：

```bash
uv run pytest tests/test_context.py tests/test_tools.py tests/test_agent.py -q
```

## MCP 支持

AgentLab 内置 MCP（Model Context Protocol）客户端，可以配置任意 MCP Server：

- `/mcp` 查看已连接的 Server 与工具，`/mcp refresh` 重新连接，`/mcp tools` 列出可用工具。
- 接入后的工具会以 `mcp__<server>__<tool>` 的形式动态出现在工具列表中，和内置工具走同一套权限判定。
- 也可以通过 `mcp_list_servers` / `mcp_list_tools` / `mcp_call_tool` 让代理自行发现和调用。
- MCP 只在 `~/.agentlab/mcp.json` 与 workspace 根目录 `.mcp.json` 加载；项目内 `.agentlab/mcp.json` 不再参与运行时配置。

# AgentLab

AgentLab 是一个用 Python 实现的 Claude Code 风格终端编码代理。这个项目主要用于学习和展示 agent 工程：代码规模保持可读，同时覆盖 agent loop、工具调用、权限、上下文压缩、会话恢复、Plan、Task、subagent、MCP 和 TUI。

当前架构的重点是 Session v4。会话不再依赖一个聚合快照，而是把“聊天事件”“任务”“计划”“大内容”“可撤销事务”拆成各自的持久化边界。关闭 AgentLab 后重新打开，运行时从 transcript 和各个独立 store 确定性恢复，而不是要求模型从一段摘要里猜当前状态。

## 当前能力

- Textual fullscreen TUI：transcript、活动状态、Task pane、输入队列、composer、subagent panel 和两行 footer。
- Provider-neutral agent loop：流式文本只用于 UI，finalized assistant message 才进入 durable transcript；tool-use 先持久化再执行。
- Session v4：append-only JSONL transcript 是会话恢复的权威事件流，Task、Plan、Artifact、Transaction 和 Subagent 分层保存。
- 项目隔离：session 只在当前 workspace 对应的 project-key 下枚举，`--resume` 精确恢复，`--continue` 恢复当前项目最近会话。
- 长上下文：自动和手动 compact 都追加 boundary，不改写旧 transcript；恢复只认最新 boundary。
- Plan 协议：`EnterPlanMode` 创建独立 Markdown，`ExitPlanMode` 读取磁盘正文并进入用户审批。
- Task 协议：`TaskCreate`、`TaskGet`、`TaskUpdate`、`TaskList` 操作每项独立 JSON，支持 owner 和双向依赖。
- Artifact：长工具结果和 subagent handoff 按 SHA-256 去重保存，transcript 只持有引用。
- Git worktree sandbox：写入先发生在隔离 worktree，审核后 apply 回主 workspace。
- `/undo`：根据 apply transaction 校验 after digest 后恢复 before artifact，不覆盖用户后续修改。
- Claude Code 风格 subagent：主 agent 和子 agent 共享 Task List，但各自使用独立 transcript 和 lifecycle metadata。
- 权限模式：`default`、`acceptEdits`、`plan`、`auto`、`dontAsk` 和显式启用的 `bypassPermissions`。
- MCP 和 Web：支持 stdio/HTTP MCP、direct MCP tool、`web_search`、`web_fetch` 和 research subagent。
- Eval Harness：`agentlab-eval` 在隔离 fixture 中运行真实 provider 评测，与日常 pytest 分开。

## 安装和运行

```bash
uv sync --extra dev
export DEEPSEEK_API_KEY="..."
uv run agentlab
```

常用入口：

```bash
uv run agentlab --cwd .
uv run agentlab --model deepseek-v4-flash
uv run agentlab --permission-mode default
uv run agentlab --resume SESSION_ID
uv run agentlab --continue
uv run agentlab --debug
uv run agentlab --help
```

`--resume` 和 `--continue` 不能同时使用。`--resume` 只接受当前 workspace 下可见的 v4 session ID；`--continue` 按最后一个有效 transcript entry 的时间选择最近会话。

## TUI 使用

普通输入直接交给 agent。`!cmd` 走相同的 shell 权限、OS sandbox 和 worktree apply 链路；`@path` 会把 workspace 文件注入 prompt。

主要 slash command：

```text
/help
/clear
/mode [MODE]
/plan [show|open|PROMPT]
/model [NAME]
/resume [SESSION_ID]
/rename TITLE
/status
/diff [latest]
/tasks
/dock [tasks|all|none|toggle]
/parallel research ...
/compact [list|show|FOCUS]
/undo [latest|TRANSACTION_ID]
/agents [show|stop]
/mcp [refresh|tools]
/doctor
/theme [auto|dark|light]
/editor [COMMAND]
/config [theme|editor] VALUE
/exit
```

`/memory`、`/hooks` 和 `/statusline` 目前只是占位入口。

常用快捷键：

- `Enter` 提交，`Shift+Enter` / `Ctrl+J` 换行。
- `Ctrl+S` 把非 shell 队列项和当前草稿 steer 到活跃 run。
- `Ctrl+O` 展开或折叠 thinking、tool output、group 和 compact 详情。
- `Ctrl+G` 使用外部编辑器编辑草稿。
- `Ctrl+T` / `Ctrl+B` 控制 Task pane。
- `Ctrl+-` 执行 `/undo latest`。
- `Ctrl+E` 打开最新 diff。
- `Ctrl+X` 打开最近的 subagent detail。
- `Shift+Tab` 循环权限模式。
- `Ctrl+C` 取消活跃 run；空闲时退出。

## Session v4

所有新会话数据都位于用户目录：

```text
~/.agentlab/
  projects/<project-key>/
    <session-id>.jsonl
    <session-id>/
      subagents/<agent-id>.jsonl
      subagents/<agent-id>.meta.json
      artifacts/<sha256>
      transactions/<transaction-id>.json
  plans/<plan-slug>.md
  tasks/<task-list-id>/<task-id>.json
```

`project-key` 由规范化 workspace basename 和路径 SHA-256 前 16 位组成。`session_start` 同时记录完整 workspace 路径，恢复时会再次校验。项目内 `.agentlab/` 仍可保存 settings、agent profile 和 worktree，但不会保存或参与枚举 session 历史。

旧磁盘数据不会被删除，但运行时不扫描、不迁移、不双写，也不会出现在 session list。历史格式说明见 `notes/35-Legacy-Session-格式说明.md`。

### Transcript

顶层 JSONL 每行都是 schema v4 envelope：

```json
{
  "schema_version": 4,
  "session_id": "uuid",
  "entry_id": "uuid",
  "parent_id": "previous-entry-id-or-null",
  "seq": 0,
  "timestamp": "RFC3339 UTC",
  "type": "session_start",
  "payload": {}
}
```

首版保持单一线性 head。文件位置和递增 `seq` 决定顺序，`parent_id` 用于检查链完整性并为后续 fork 留接口。主要 record type 包括：

- `session_start`：workspace、task-list ID、provider/model、版本和初始标题。
- `message`：规范化 user/assistant/tool content blocks。
- `session_metadata`：标题等可变展示信息。
- `compact_boundary`：摘要、压缩范围、保留 entry IDs 和 token 统计。
- `plan_state` / `plan_file_reference`：Plan 生命周期和 compact 后重挂载。
- `task_reminder`：未完成任务的精简注入。
- `verification`：独立 verifier 报告。
- `transaction_event` / `subagent_event`：事务和子 agent 生命周期引用。

assistant tool-use 必须先写入并 flush，工具才会执行。恢复时若发现没有对应 tool-result 的 tool-use，运行时追加确定性的 interrupted tool-result，不自动重跑可能有副作用的工具。

每个 transcript 使用 session 生命周期独占锁。`TranscriptWriter` 通过有界队列和单 writer task 保证顺序；关键边界会 fsync。最后一行如果是崩溃留下的不完整 JSON，会先隔离到同 session 的 `.corrupt/` 再截断；中间损坏、seq 断裂或 parent 不匹配会直接报完整性错误。

### Catalog 和恢复

`SessionCatalog` 不维护全局索引。它只枚举当前 project-key 顶层的 `*.jsonl`，读第一条 header，再从文件尾部反向寻找最新 metadata/message。子 agent transcript 位于 session 子目录，不会混入顶层列表。

恢复时会生成两个 projection：

- active model context：最新 compact summary、retained messages、boundary 后消息，以及需要注入的 Plan/Task 状态。
- TUI history：从 durable message 懒加载完整历史，不把 streaming delta 重复显示成消息。

## 上下文压缩

compact 是追加事件，不是重写历史：

1. flush transcript，固定参与压缩的 entry IDs。
2. 按完整回合选择较老 source 和紧邻 boundary 的 retained suffix，不拆开 tool-use/tool-result。
3. 摘要成功后追加 `compact_boundary`。
4. 新 entry 的 parent 指向 boundary，旧 retained entry 不复制、不改 parent。
5. 有 Plan 时追加 `plan_file_reference`；有未完成 Task 时追加 `task_reminder`。
6. active context 从最新 boundary 重建。

只有一个必须保留的活跃回合时不会写空 boundary。连续多次 compact 只认最新 boundary；旧摘要继续留在 transcript 供审计。摘要生成失败不会改变 durable 或内存状态。

详细设计见 `notes/11-上下文压缩设计.md` 和 `notes/34-Session-v4-分层持久化设计.md`。

## Plan

模型通过 `EnterPlanMode` 进入规划：

1. `PlanStore` 创建全局唯一 slug 和 `~/.agentlab/plans/<slug>.md`。
2. transcript 追加 `plan_state=entered`。
3. 每次模型调用前从磁盘读取完整草稿。
4. 权限服务只给当前精确 plan path 发写 capability，不放宽 workspace path guard。

`ExitPlanMode` 会重新读取 Markdown，空文件不能提交。等待用户审批时 durable state 仍是 entered；批准后完整正文进入 tool-result，transcript 追加 approved state，文件改成只读。拒绝后保留文件和 plan mode 继续修改。approved Plan 不再每轮注入，compact 后通过 plan reference 重新附加。

approved 文件缺失或 hash 不一致时，可以从批准时的 transcript 正文恢复并显示完整性警告；active draft 缺失时会停止恢复，不用摘要猜计划。

## Task

工具面只保留：

```text
TaskCreate(subject, description?, activeForm?, metadata?)
TaskGet(taskId)
TaskUpdate(taskId, subject?, description?, activeForm?, owner?, status?, addBlocks?, addBlockedBy?, metadata?)
TaskList()
```

每个 Task 固定保存 `id`、`subject`、`description`、`activeForm`、`owner`、`status`、`blocks`、`blockedBy` 和 `metadata`。状态只有 `pending`、`in_progress`、`completed`。

Task ID 在一个 task-list 内单调递增，`.high-water` 防止删除后复用。依赖更新在 list 级锁内双向维护，通过小型 journal 保证多文件写入可恢复；不存在的依赖、自引用和依赖环都会被拒绝。有未完成 `blockedBy` 的 Task 不能进入 `in_progress` 或 `completed`。

Task 不会每轮塞进模型上下文。新建/恢复后的首次调用、compact 完成后，以及距上次 reminder 或 Task 工具调用满 5 个 assistant 回合时，系统只注入未完成任务的 ID、subject、owner、status 和 blockedBy；详情由 `TaskGet` 按需读取。

## Artifact、Transaction 和 Subagent

`ArtifactStore.put(bytes)` 以 SHA-256 为文件名，相同内容只保存一次。读取时重新校验 hash。v4 暂不做垃圾回收。

`TransactionStore` 只保存 sandbox apply 的 before artifact、before/after digest、路径、状态和 transcript entry 引用。`/undo` 先检查当前文件仍匹配 after digest；文件被用户或其他进程继续修改后会拒绝覆盖。

主 agent 与子 agent 共享 `task-list-id`，所以能通过 Task owner 协作；每个子 agent 仍有自己的 transcript 和 `.meta.json`。主进程重启后，磁盘上仍处于 running 的子 agent 会标成 interrupted，不自动复活或重跑。

## 权限和 Sandbox

- `default`：只读直接执行，写入、可变 shell、网络和外部副作用请求审批。
- `acceptEdits`：普通 workspace 编辑可直接执行，敏感路径、安装、迁移、网络仍审批。
- `plan`：允许只读探索和精确 active plan path 编辑，普通 workspace 写入被模式阻断。
- `auto`：普通编辑自动执行，可变 shell 仍经过 reviewer 和 sandbox。
- `dontAsk`：需要询问的动作直接拒绝。
- `bypassPermissions`：只能通过危险开关和二次确认启用，仍不能越过 protected path、SSRF 和 OS sandbox 等硬边界。

所有工具参数使用 Pydantic 校验；workspace 文件路径经过 path guard。Plan 文件是唯一允许通过精确 capability 写入的 workspace 外路径。权限规则集中在 `permissions.py`，provider 差异集中在 `providers/`。

配置优先读取：

```text
~/.agentlab/settings.json
<workspace>/.agentlab/settings.json
<workspace>/.agentlab/settings.local.json
```

macOS shell 默认使用 Seatbelt。写工具和可变 shell 的工作结果先进入 `.agentlab/worktrees/<session>/<run>/`，通过 diff 审批和冲突检查后才 apply。

## MCP 和 Web

MCP 配置可放在 `~/.agentlab/mcp.json` 或 workspace `.mcp.json`。支持 stdio 和 Streamable HTTP server。read-only/safe direct tool 可自动执行，外部副作用仍走权限审批。

`web_search` 和 `web_fetch` 通过内部 provider 链提供稳定工具接口。公网 hostname 首次访问需要确认；localhost、IP、私网解析和跨域绕过会拒绝。多来源调研可交给 `Agent(agent="research")`，主上下文只接收 compact handoff 和 artifact refs。

## 代码结构

```text
agentlab/
  cli.py                    Typer 入口、resume/continue
  session_runtime.py        组合 v4 stores 并提供运行时 projection
  core/
    agent.py                主 agent loop
    context.py              上下文组装和 compact
    subagent.py             子 agent runtime
    verification.py         run-level verifier
    sandbox.py              Git worktree sandbox
  storage/
    paths.py                用户级路径和 project-key
    transcript.py           reader/writer、锁、损坏恢复
    catalog.py              无索引 session 枚举
    tasks.py                per-task JSON 和依赖 journal
    plans.py                Markdown Plan
    artifacts.py            内容寻址 artifact
    transactions.py         apply/undo transaction
    subagents.py            child transcript 和 lifecycle metadata
  providers/                Provider 适配
  tools/                    工具、Pydantic 参数和 registry
  tui/                      Textual state、reducer、widgets、runtime
  permissions.py            集中权限策略
tests/                      单元和集成测试
evals/                      真实 provider 评测场景
notes/                      中文设计笔记
```

依赖方向保持为：CLI/TUI 组合 runtime，agent loop 依赖抽象 store 和 tool registry，storage 不反向依赖 TUI 或 provider。

## 测试

```bash
uv run pytest tests/test_storage_v4.py -q
uv run pytest tests/test_session.py -q
uv run pytest tests/test_context.py -q
uv run pytest tests/test_agent.py -q
uv run pytest tests/test_tools.py -q
uv run pytest -q
uv run agentlab --help
```

Session v4 的重点测试覆盖 transcript chain、锁和写入顺序、尾行修复、中间损坏拒绝、catalog 项目隔离、compact 恢复、Plan hash fallback、Task 高水位/依赖/journal、interrupted tool-use、subagent 恢复和 transaction undo。

真实模型评测独立运行：

```bash
uv run agentlab-eval
uv run agentlab-eval list
uv run agentlab-eval run bugfix_verify --headless
uv run agentlab-eval run --suite smoke --headless
uv run agentlab-eval report latest
```

## 当前取舍

本项目还未投入日常生产使用，因此 Session v4 优先保证当前架构清晰，没有为历史数据增加迁移层。当前也不实现 session fork、多 leaf、跨设备同步、Artifact GC、Task 历史版本和跨进程后台 supervisor；`entry_id`、`parent_id` 和分层 store 已为这些方向保留演进空间。

设计总览见 `notes/00-架构总览.md`。Session v4 的完整取舍见 `notes/34-Session-v4-分层持久化设计.md`。

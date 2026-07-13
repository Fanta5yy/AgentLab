# AgentLab

AgentLab 是一个用 Python 实现的 Claude Code 风格终端编码代理。它参考 Claude Code 公开可观察的交互方式：fullscreen TUI、结构化 transcript、权限模式切换、slash command、可折叠活动流和固定审批条；不复制、兼容或声称使用 Claude Code 的内部实现。

项目定位是学习型和展示型：代码规模足够小，可以完整讲清楚 agent loop、工具系统、权限控制、session 和 TUI 渲染；架构又保留了 provider、tool、hooks、MCP、subagent 等后续扩展入口。

## 当前能力

- Textual fullscreen TUI：顶部 session line、中间内容主导的结构化 transcript、固定 DecisionBar / prompt、低噪 status bar，以及只在有活跃事项时出现的 workspace dock。
- Claude Code / OpenCode 风格 transcript：用户消息渲染为左侧细线的深色输入块，assistant 最终回复是主视觉 Markdown 文本，表格、标题、列表、代码块和行内代码会在终端内渲染；agent loop 中的 `Thinking / Running tool / Waiting approval / Verifying` 显示为稳定状态行。成功只读小工具聚合成摘要，当前工具用一行式活动提示，审批、错误、写入、shell、sandbox diff 和 verification 保留独立块；Task List 在当前 run 中显示为 `# Todos` block，subagent 在父 transcript 中只显示 compact row，点进 child-session detail 才看子 agent 的完整执行流。
- TUI 状态投影层：`runtime event -> TUI state -> presentation model -> widget`，把 pending 审批、plan 输入、task/subagent dock 和 status summary 从 Textual App 主体里拆出；工具、活动、任务、worker 和 run 状态都有独立 presentation helper。
- 流式输出优化：assistant delta 会短暂批量刷新，tool progress 会节流到对应 activity/widget，不再每个 token 或 stdout chunk 都重刷整个 run block。
- 鼠标滚轮/触控板滚动：App 层全局捕获滚动事件，转发到 transcript。
- Auto-follow：默认跟随到底部；用户向上滚动后暂停；回到底部后恢复。
- Slash command 菜单：输入 `/` 展示可过滤命令列表，`/resume`、`/rename`、legacy `/rewind` 支持二级交互。
- 权限模式快捷键：`Shift+Tab` / `Alt+M` 循环 `default -> acceptEdits -> plan -> auto`；`dontAsk` 只通过 CLI、配置或 slash command 显式进入，`ask` 只是 `default` 的兼容别名。
- 固定审批条：写文件、shell 和最终 sandbox apply 需要确认时，输入框上方显示紧凑 DecisionBar，支持 `1/y/Enter` 批准、`2/n/Esc` 拒绝、`3` 或直接输入反馈让 agent 换方案；tool step 只保留活动细节，不再塞大块按钮。
- Plan Mode V2：`plan` 模式下先只读探索，必要时用选项向用户提问，完成后用结构化计划卡片等待批准、继续规划或取消；计划同时写入 session 的 `plans.json` 当前快照和可编辑 Markdown artifact。
- Diff 审阅：写工具在审批前生成带文件状态、增删统计、hunk 和行号的结构化 unified diff；transcript 只保留首个 hunk 摘要，点击摘要、`Ctrl+G` 或 `/diff` 可进入按文件浏览的审阅视图。最终 sandbox diff 使用同一套结构，`auto` apply 后也能回看本轮改动。
- 选择性目标驱动 Agent loop：简单问答和一次性工具任务自然收尾；已批准 plan、显式 verifier continuation 或 `verification_mode=always` 才进入 verification，预算用尽会暂停而不是直接失败。
- 内置工具：`read_file`、`read_tool_result`、`read_artifact`、`list_dir`、`search_text`、`glob_files`、`web_search`、`web_fetch`、`edit_file`、`apply_patch`、`write_file`、`run_shell`、`Agent`、`SendMessage`、`ask_user_question`、`propose_plan`、`task_create`、`task_update`、`task_list`、`task_get`。
- Task List：复杂任务可维护 Claude Code 风格 structured task ledger，状态收敛为 `pending/in_progress/completed/cancelled`，写入 session 并在当前 run 的 `# Todos` block 中展示；底部 TaskDock 只作为未完成任务摘要，不再长期占高度。Task 是计划和进度账本，不是 DAG workflow、后台 scheduler 或 stop gate。
- 会话持久化：每个 session 是 `.agentlab/sessions/<session_id>/` 目录，`transcript.jsonl` 保存 append-only 事件流，`tasks.json` 保存当前 Task List 快照，`agents.json` 保存当前 subagent worker 快照，`plans/` 保存 plan 快照和 Markdown artifact，子 agent transcript 和结构化结果落到 `agents/<agent_id>/transcript.jsonl`、`agents/<agent_id>/result.json`，大工具输出落到各自 session 的 `tool-results/`；模型用 `read_artifact` 读取 tool settlement 返回的 `artifact_ref/result_ref/transcript_ref`，`read_tool_result` 只保留给 legacy spill 路径。
- Eval Harness：独立的 `agentlab-eval` 用真实 provider 在隔离 fixture 中跑可复现评测，不进入日常 `pytest`。V1 包含 bugfix + verification、plan 到多文件执行、权限拒绝后的恢复三个场景；每次 attempt 保存 session、sandbox diff、verifier 输出、结构化指标和最终报告到 `.agentlab/evals/runs/`。评测 TUI 会自动提交任务并展示与普通 run 相同的 transcript，审批由 case 的脚本策略自动决策。
- 快捷输入：`!cmd` 直接走同一套 shell 工具审批、OS sandbox 和 worktree apply 链路；`@path` 将文件内容注入 prompt。
- Token-native 上下文预算：默认有效窗口 `200k tokens`，DeepSeek v4 profile 记录 provider 最大 `1M tokens`，自动压缩在 70% 左右触发并尽量收敛到 `40k tokens`。
- 长任务预算：默认 `40` 次 provider turn、`240` 个工具步骤；最后一轮禁用工具生成阶段性总结，工具步骤只作为防循环保险丝。
- 智能压缩和可见 compaction：`/compact`、post-tool budget gate 和 context overflow retry 都会写入 compaction boundary；完整 transcript 留在 JSONL，TUI 会在处理过程区显示可展开阅读的压缩摘要。
- macOS Shell OS sandbox：`run_shell` 默认通过 `sandbox-exec` 运行，清理敏感环境变量、网络默认审批、拒绝读常见凭据，并限制写入范围；命令默认超时 120s、最大 600s，长输出只给模型 preview，完整内容落到 `tool-results/`。
- 文件读取边界：`read_file` 小文件直接返回，大文件按 `offset_line/limit_lines` 分页，默认每页最多 2000 行，二进制文件直接拒绝。
- 文件变更边界：`apply_patch` 支持一次校验并应用多个文件的新增、修改、删除和移动；任意 hunk 失败时整次变更不落盘。`batch_replace` 已移除，`write_file` 和 `edit_file` 保留用于整文件写入及单文件精确替换。
- Git worktree sandbox：写工具和可变 shell 先在 `.agentlab/worktrees/<session>/<run>/` 中修改，最终 diff 通过后才 apply 回主 workspace。
- `/undo` 支持撤销最近一次 apply transaction；legacy `/rewind` 只服务旧 checkpoint session。
- 状态栏 `ctx` 显示当前 active context token 估算，例如 `30k/200k (15%)`。
- Claude Code 风格 subagent：内置只读 `explore`、`research`、`plan`，并预留 `general-purpose` 写入型 profile；支持 `.agentlab/agents/*.md` 项目级自定义 agent。模型通过 `Agent(...)` 启动前台或后台 worker，通过 `SendMessage(agent_id=..., wait=true)` join 或读取 terminal result。内置只读 subagent 默认自动允许，不再弹审批；子 agent 使用 fresh context，不继承父聊天历史；完整 transcript 和 `result.json` 留在 `agents/<agent_id>/`，父级只显示 compact row 和 `ctrl+x` 入口，`/agents show <id>` 或 `ctrl+x` 会打开 child-session detail。详见 `notes/24-Claude-Code风格Subagent底座设计.md` 和 `notes/25-Web调研委派设计.md`。
- Web 调研闭环：`web_search` / `web_fetch` 是只读、plan-safe 的原生入口。`web_search` 底层可用 Tavily MCP，但 Tavily 是内部 provider，不作为裸 MCP 工具暴露给模型；`web_fetch` 直接 HTTP 获取网页并支持 markdown/text/html。简单事实由主 agent 快速查询，多来源、最新动态、竞品或框架文档调研优先派 `Agent(agent="research")`。Tavily quota/plan limit 会被标成真实错误，backend quota 或 artifact 猜路径连续失败会触发 research loop breaker，要求模型基于已有来源回答并说明限制。
- MCP 集成：读取 `~/.agentlab/mcp.json`、workspace `.mcp.json` 和 legacy `.agentlab/mcp.json`，支持 stdio 和 Streamable HTTP server；模型每轮都能看到当前 MCP server 摘要，可按需 discovery 并调用非内部的 `mcp__server__tool`，read-only/safe 工具自动执行，外部副作用工具走审批。

以下入口仍然是占位或后续增强：hooks 配置、状态栏脚本、theme editor、provider 精确 tokenizer/rate limit、跨进程后台 supervisor 和 Dynamic Workflow。

## 安装和运行

安装依赖：

```bash
uv sync --extra dev
```

配置 DeepSeek API key：

```bash
export DEEPSEEK_API_KEY="..."
```

启动：

```bash
uv run agentlab
```

常用参数：

```bash
uv run agentlab --cwd .
uv run agentlab --model deepseek-v4-flash
uv run agentlab --permission-mode default
uv run agentlab --resume SESSION_ID
uv run agentlab --debug
uv run agentlab --shell-sandbox-backend auto
uv run agentlab --shell-network-policy deny
uv run agentlab --help
```

## 真实模型评测

评测命令与日常单元测试分开：它会复制 `evals/cases/<case>/fixture/` 到新的 workspace，初始化 Git 基线，再调用真实模型。因此有 API 成本和随机性，不会在每次 `uv run pytest` 或普通 PR 中自动执行。

第一次体验只需要运行：

```bash
uv run agentlab-eval
```

终端会用中文列出三个任务。输入编号后，AgentLab TUI 自动打开并开始任务；你只需要看它怎么读文件、调用工具、改代码和给出结果。任务结束后先看 TUI 最后的 `eval PASSED` 或 `eval FAILED`，不必先理解报告目录、headless、suite 或 repeat。

```bash
# 查看可用场景
uv run agentlab-eval list

# 默认启动 TUI，自动提交场景任务；完成后保留界面供查看 transcript 和 diff
uv run agentlab-eval run bugfix_verify

# 无界面单次运行，适合脚本或快速回归
uv run agentlab-eval run permission_recovery --headless

# 批量 smoke 或重复运行必须使用无界面模式
uv run agentlab-eval run --suite smoke --headless
uv run agentlab-eval run bugfix_verify --headless --repeat 3

# 查看最近一次报告
uv run agentlab-eval report latest
```

`case.toml` 定义模型预算、初始权限模式、脚本化审批和预期 runtime event；`task.md` 是真实用户任务；`verify.py` 用 fixture 中的测试和 session event 判定结果。未知的审批请求默认拒绝，评测固定拒绝网络，并且不会读取用户的 MCP 配置。报告优先记录 provider usage；provider 没有返回 usage 时会标注为 token estimate，不会伪装成真实成本。完整取舍见 `notes/28-评测Harness设计.md`。

## TUI 使用

普通输入会发送给 agent：

```text
帮我解释这个项目的 agent loop
```

Slash commands 由 TUI 本地处理：

```text
/help
/clear
/mode plan
/plan [prompt]
/plan show
/plan open
/mode next
/model deepseek-v4-pro
/resume [SESSION_ID]
/rename [title]
/init
/status
/tasks
/compact [focus]
/compact list
/compact show [latest|compaction_id]
/undo [latest|transaction_id]
/rewind [latest|checkpoint_id] [code|conversation|both]
/agents
/agents show <agent_id>
/agents run <agent> <task>
/mcp
/mcp refresh [server]
/mcp tools [server]
/doctor
/exit
```

占位命令也会出现在菜单里，便于后续扩展时不推翻 TUI 结构：

```text
/memory
/hooks
/statusline
/theme
/config
```

快捷输入：

```text
!pytest
!git status
帮我解释 @agentlab/core/agent.py
```

快捷键：

- `Shift+Tab` / `Alt+M`：循环权限模式。
- `PageUp` / `PageDown`：滚动 transcript。
- `Ctrl+Home` / `Ctrl+End`：跳到顶部或底部。
- `Up` / `Down`：输入框为空时按行滚动 transcript。
- 鼠标滚轮/触控板：滚动 transcript。
- 鼠标选中 transcript 文本：自动复制到剪切板，方便把 agent 对话记录贴到调试工具或 issue 里。
- `y` / `Enter`：批准当前确认。
- `n` / `Esc`：拒绝当前确认；计划卡片中 `Esc` 表示取消计划。
- 运行中 `Esc`：第一次只提示，5 秒内第二次中断当前 run。
- `Ctrl+C`：运行中请求取消；空闲时退出。
- `Ctrl+D`：退出。
- `Ctrl+L`：清空当前输入。
- `Ctrl+G`：打开当前 run 最新可用 diff；审阅视图中 `Left` / `Right` 切换文件，`[` / `]` 切换 hunk，`c` 复制当前文件 patch，`Esc` 返回 transcript。

## 权限模式

- `default`：默认审批模式。只读工具直接执行；写文件、session mutation、未知/可变 shell、网络 shell 和外部副作用工具需要确认。旧值 `ask` 会在读取时归一成 `default`。
- `acceptEdits`：普通 workspace 文件编辑直接执行；`mkdir/touch/mv/cp/rm/rmdir/sed -i` 这类简单工作区文件 shell 在 sandbox/worktree 保护下可自动执行；protected path、安装、迁移、网络和外部副作用仍需确认。
- `plan`：暴露 workspace 读工具、只读 shell、`ask_user_question`、`propose_plan`、任务读取工具、plan-safe MCP，以及只允许写 session plan markdown 的写工具；普通文件编辑、`Agent` / `SendMessage`、`task_create/update`、外部副作用会被 `blocked_by_mode`，不会弹审批。
- `auto`：只读和普通 workspace 编辑自动执行；shell 写入/格式化走本地规则 reviewer 和 sandbox；安装、迁移、网络、外部 MCP 副作用和 protected path 升级用户审批。它不是完全访问模式。
- `dontAsk`：只执行只读工具和显式 allow 规则；任何本来需要 prompt 的动作直接阻断，不打开审批 UI。

用户侧权限规则对齐 Claude Code 的 `Tool(specifier)` 形式，而不是把内部 capability 暴露给配置。v1 支持 `Read(path)`、`Edit(path)`、`Bash(command-prefix)`、`mcp__server`、`mcp__server__*`、`mcp__server__tool` 和 `Agent(name)`；优先级固定为 `deny -> ask -> allow -> mode fallback`。内部实现仍会给工具声明 `read_workspace`、`write_workspace`、`run_shell`、`network`、`external_side_effect`、`session_mutation`、`subagent`、`dangerous` 等 capability，方便模式 fallback、protected path、MCP 和 sandbox 策略复用。

所有工具参数都通过 Pydantic 校验。文件路径必须位于当前 workspace 内。`.git`、`.agentlab`、`.mcp.json`、`.claude*`、`.env*`、私钥和 `*.pem` / `*.key` 不会被自动批准编辑。

权限判断内部区分 `allow`、`review_required`、`hard_deny`、`blocked_by_mode` 和 `blocked_by_sandbox`。`plan` / `dontAsk` 下副作用通常是 `blocked_by_mode`；`default` / `acceptEdits` 下可审副作用交给用户；`auto` 下可审副作用先走零成本本地规则 reviewer。

`run_shell` 要求模型提供 `command`、`purpose` 和 `expected_effect`。DecisionBar 会展示命令目的、预期影响、风险和策略原因；除了 Approve / Reject，也可以直接在输入框反馈，让 agent 换方案。

Shell 配置可以放在 `~/.agentlab/config.toml`、`agentlab.toml` 或 `.agentlab/local.toml`：

```toml
[shell]
sandbox_backend = "auto"   # auto | seatbelt
network_policy = "ask"     # deny | ask | allow
auto_allow_sandboxed = true
allow = ["npm run lint"]
ask = ["python scripts/"]
deny = ["pytest --update-snapshots"]
```

AgentLab 不提供 `bypassPermissions`，也不支持把 shell sandbox 关成普通 subprocess。macOS v1 使用 Seatbelt；非 macOS 或缺少 `sandbox-exec` 时，需要 OS sandbox 的 shell 命令会拒绝执行。

## MCP 配置

MCP server 可以放在全局 `~/.agentlab/mcp.json`，也可以放在 workspace 根目录的 `.mcp.json`。全局配置适合 Playwright、Tavily、GitHub 这类常用服务，这样从任意目录启动 `agentlab` 都能用；workspace `.mcp.json` 兼容 Claude Code 的项目共享格式，适合项目专属 server，且同名 server 会整条覆盖全局配置。旧的 `.agentlab/mcp.json` 仍会读取，但只作为 legacy/local 兼容路径，并会提示迁移到 `.mcp.json`。AgentLab 不读取 Claude Code 的 `~/.claude.json`，避免误碰 Claude 的 OAuth、缓存和私人状态。注意：Tavily 现在被当作 `web_search` 的内部搜索后端，`mcp__tavily__*` 和 `mcp_call_tool(server="tavily")` 不会作为 agent 可调用工具暴露；需要搜索或读取网页时用 `web_search` / `web_fetch`。

```json
{
  "mcpServers": {
    "playwright": {
      "type": "stdio",
      "command": "npx",
      "args": ["@playwright/mcp@latest"],
      "alwaysLoad": false,
      "toolAllowlist": ["browser_navigate", "browser_snapshot"],
      "planSafeTools": ["browser_navigate", "browser_snapshot"]
    },
    "github": {
      "type": "http",
      "url": "https://example.com/mcp",
      "headers": {
        "Authorization": "Bearer ${GITHUB_TOKEN}"
      },
      "toolAllowlist": ["search_repositories", "get_file_contents", "list_issues"]
    }
  }
}
```

`type` 可以写 `stdio`、`http`、`streamable-http` 或旧字段 `transport`；HTTP 会归一到当前的 Streamable HTTP client。`sse` 和 `ws` 会解析出清晰的 unsupported error，后续再补。`toolDenylist` 永远拒绝；`toolAllowlist` 非空时只暴露名单内工具；`alwaysLoad: true` 会在首轮模型调用前预发现该 server 的工具。MCP 自带 `readOnlyHint` 或配置里的 `planSafeTools` 会被当作 plan/dontAsk read-only path 中可自动执行的 safe 工具；未分类或 destructive 工具在执行模式下可见并走审批，在 `plan` / `dontAsk` 中拒绝外部副作用。`${ENV_VAR}` 会从环境变量展开，缺失变量只显示变量名，不打印真实 key。

## 架构

```text
agentlab/
  cli.py               Typer 入口
  core/
    agent.py           agent loop 和工具调用编排
    diff.py            结构化 diff、hunk、行号和 unified patch 序列化
    diff_preview.py    写文件类工具的只读 diff 预览
    context.py         历史上下文装配和 compaction
    models.py          typed runtime models
    subagent.py        subagent definition、只读运行时和后台 supervisor
    tool_executor.py   工具执行和权限前置
  tui/
    app.py             Textual UI、transcript、slash command、审批和计划卡片
    diff_view.py       统一视图 diff 审阅器和 transcript 摘要
    models.py          TUI view model 和占位扩展字段
    state.py           TUI 状态投影、pending 决策和 dock/status 摘要
    presentation.py    run/tool/activity/task/subagent 的展示模型和降噪规则
  providers/           模型 provider 抽象和 DeepSeek 实现
  tools/               工具注册表、文件/shell 工具、计划工具和任务状态工具
  mcp/                 MCP 配置解析、客户端管理和工具发现
  permissions.py       权限模式、shell policy、路径保护
  shell_config.py      shell 配置加载
  shell_policy.py      shell 风险分类和权限报告
  shell_runner.py      macOS Seatbelt shell runner
  session.py           session 目录、transcript、task 快照、tool result、apply transaction 和 checkpoint 元数据
  hooks.py             后续扩展用 hook 协议占位
```

核心边界：

- `LLMProvider.stream()` 是主接口；`complete()` 作为非 streaming、摘要生成或回退路径。
- `LLMProvider.model_context_profile()` 返回 provider 最大窗口、AgentLab 有效窗口和最大输出限制；`count_tokens()` 和 `compact_context()` 是 provider 可选扩展点。
- `CodingAgent` 负责模型循环、权限判断、审批、结构化事件发送和工具结果回填。
- `VerificationGate` 负责判断一次候选收尾是否需要验收；`RunVerifier` 只在持久目标场景做无工具验证，决定完成、继续、需要用户输入或暂停阻塞。
- `ToolExecutor` 负责批量工具调度、worktree sandbox 启动、审批记忆和读工具并发/写工具串行。
- `ToolRegistry` 负责工具 schema、参数校验和执行分发；MCP discovery 后会把非内部外部工具映射成 `mcp__server__tool` schema，plan 模式只暴露 safe/read-only，执行模式下非 safe 工具走审批。Tavily 这类 internal provider 不进入模型 schema，只供 `web_search` 内部调用。
- TUI 只处理交互展示：输入、模式切换、slash command、审批、计划卡片、diff 展示和 transcript 更新；运行事件先进入 TUI 状态投影，再由 presentation helper 决定默认显示成状态行、inline tool row、block detail 还是 dock row。
- `SessionStore` 负责 append-only event log、任务快照、plan 快照和 Markdown artifact、compaction boundary、apply transaction、`/undo` 和 legacy checkpoint/rewind。
- `ContextManager` 把完整 transcript、任务快照、active approved plan、活跃 prompt window 和项目指令文件分开；项目指令、任务状态和计划状态每轮重新注入，不进入压缩摘要。
- 提示词工程采用分层装配：主 agent 保持短系统提示词，项目规则、subagent snapshot、Task List、Active Approved Plan、compaction summary 和 recent tail 每轮动态注入；subagent、verifier 和 compaction summary 各自使用专门 prompt，避免把所有控制逻辑堆进一段巨型 system prompt。详见 `notes/20-✅提示词工程设计.md` 和 `notes/24-Claude-Code风格Subagent底座设计.md`。

## 结构化事件

Agent loop 会发送结构化 runtime event，TUI 根据 `run_id` 和 `tool_call_id` 更新同一个 run block。持久化到主 session 的常见事件包括：

```text
run_started
model_started
assistant_delta
assistant_message
assistant_progress
verification_started
verification_finished
verification_skipped
run_continued
tool_requested
permission_requested
tool_started
tool_progress
tool_finished
plan_question_requested
plan_question_answered
plan_proposed
plan_reviewed
plan_tool_result
task_created
task_updated
task_listed
agent_started
agent_tool_requested
agent_task_updated
agent_finished
agent_failed
sandbox_started
sandbox_started
sandbox_diff_ready
sandbox_apply_requested
sandbox_applied
sandbox_discarded
sandbox_apply_failed
undo_applied
run_finished
run_paused
run_failed
run_cancelled
```

这些 runtime event 是 TUI 恢复结构化 transcript 的主要来源。subagent 内部的 `agent_model_started`、`agent_assistant_message`、`agent_tool_started` 和 `agent_tool_finished` 默认只作为实时 progress event 送到 TUI，并写入子 session 的 `agents/<agent_id>/transcript.jsonl`，不再全量落进主 session runtime event。TUI 内部仍兼容部分历史 `subagent_*` 事件名，但模型可见协议已经收敛到 `Agent` / `SendMessage`。

## Plan artifact

计划不是只存在 assistant 消息里的 markdown。`propose_plan` 会先写 `plan_event` 审计账本，再维护 session 内的 `plans/plans.json` 当前快照，并把正文落到 `plans/<plan_id>.md`。用户可以用 `/plan show` 查看当前计划状态，用 `/plan open` 拿到 Markdown 文件路径后自行编辑；下一轮模型调用或 resume 前，AgentLab 会检测文件 hash，发现改动就追加 `source=user_edit` 的 `plan_event` 并更新快照。

`ContextManager` 每轮注入的是 active approved plan 全文，而不是从聊天历史猜计划，也不再只截取计划开头。这样 compaction 可以压缩旧对话，但不会把当前 approved plan、Validation 和 Done When 压没。批准计划后会向模型追加执行阶段 reminder，后续 `task_create` 默认带上 active `plan_id`，让 Task List 负责展示执行进度；run-level verifier 会以 session 内 active approved plan 作为验收契约，不由 task 状态强制触发。

## 任务列表和 subagent

任务列表不是从 assistant 的 markdown checkbox 解析出来的 UI 装饰，而是 agent loop 可读写的后端 Task List。模型通过 `task_create`、`task_update`、`task_list` 和 `task_get` 更新或读取状态；`SessionStore` 把每次变化追加为 `task_event`，同时维护 session 内的 `tasks.json` 当前快照；`ContextManager` 每轮注入精简 task list snapshot；TUI 只负责展示同一份状态。

Task List 支持 `pending`、`in_progress`、`completed`、`cancelled` 四种状态。`task_create` 默认创建 `pending`；模型真正开始处理某项时用 `task_update(status=in_progress)` 标记，完成时标 `completed`，不再需要时标 `cancelled`。同一时间仍只允许一个 main-owned task 处于 `in_progress`，避免主线进度混乱；但 pending 或历史 in_progress task 不会阻止用户插话、普通聊天或当前 run 自然结束。`depends_on`、`blocks`、`verify_commands`、`evidence` 等字段保留为展示、恢复和未来 workflow 元数据，本轮不做 DAG 自动解锁或命令验收。

Task 可以带 `execution_hint`、`workspace_scope` 和 `parallel_group`。这些字段只帮助主 agent 判断“主线串行、只读 subagent、未来隔离写入或并行分组”，不会自动启动后台 worker，也不会把每个 task 默认派给子 agent。当前状态始终以 session 目录中的 `tasks.json` 为准；聊天历史被 compaction 后，主 agent 仍会在每轮上下文里看到精简 task snapshot。

`Agent(...)` 会启动一个独立 subagent。v1 只执行只读 `explore`、`research`、`plan`；`general-purpose` 作为写入型 profile 预留在 schema 中，但会被标记为 reserved。内置只读 subagent 在默认权限下自动执行，未知、写入型或外部副作用 MCP 仍走审批或被拒。每个子 agent 都有独立 context window、工具白名单、权限模式和预算，完整 transcript 写到父 session 的 `agents/<agent_id>/transcript.jsonl`，结构化结果写到 `agents/<agent_id>/result.json`。中间工具结果留在子上下文里，子 agent 自己产生的 spill 结果也从自己的 `tool-results/` 读取；主上下文直接接收 compact handoff，同时保留 `result_ref/transcript_ref/artifact_ref` 给 `read_artifact` 精确读取。

`web_search` 和 `web_fetch` 是 AgentLab 原生的只读 Web 工具。`web_search` 目前用 Tavily MCP 做内部搜索 provider，但模型只看到 AgentLab 自己的参数：`max_results` 默认 8、最大 20，`search_type=auto|fast|deep`，`livecrawl=fallback|preferred`，`max_context_chars` 最大 50k；单次 backend 响应限制在 256 KiB。`web_fetch` 不再走 Tavily extract，而是直接 HTTP GET，只允许 http/https，默认 30s、最大 120s，响应体最大 5 MiB，拒绝图片和非文本 MIME，HTML 默认转 Markdown。主 agent 默认只适合做 quick lookup；多来源核对、最新动态、竞品/框架文档调研、深度研究优先派 `Agent(agent="research")`。Tavily 返回 429/432/plan limit 等 payload 时会进入 `web_quota_exceeded`，不会再伪装成成功结果。

`Agent(background=true)` 会把子 agent 作为当前 TUI 进程内的后台 worker 启动，工具调用立即返回 `agent_id`、`transcript_ref` 和 `result_ref`；worker 后续状态写入 `agents.json`，完成后写 `result.json`、task evidence 和 runtime event。后台 worker 退出 AgentLab 后不会继续跑，正在运行的记录会标为 `paused`；`/agents resume <agent_id>` 复用同一个 agent id 和 transcript，不创建 linked continuation。

TUI 展示上，任务列表进入当前 run 的 transcript block，标题固定为 `# Todos`，用 `[ ]`、`[•]`、`[✓]`、`[-]` 表达 pending/current/completed/cancelled。底部 TaskDock 只在存在 `pending` 或 `in_progress` 任务时显示一行摘要；全部完成或取消后自动折叠，完整列表仍可用 `/tasks` 查询。旧 session 里的 `ready/blocked/failed` 会按 legacy 状态降级成 `pending` 展示，并保留 blocker/next_action/evidence 文本。

Subagent 在父级 transcript 中只显示 compact row，例如 `research Task - 调研 OpenAI 最新动态` 和 `↳ WebFetch · 3 toolcalls · result pending`。底部 SubagentDock 也只是活跃/异常 worker 的入口，无 active/blocked/failed/paused 内容时不占高度。`ctrl+x` 会进入第一个 subagent 的 child-session detail，`Esc` 返回父 transcript，左右键在 sibling subagents 间切换；`/agents show <agent_id>` 也会打开同一个 detail view。child view 读取 live view model 或 `agents/<agent_id>/transcript.jsonl`，再复用主 transcript 的 run 展示规则渲染子 agent 自己的 prompt、thinking/status、工具行、assistant 正文和 footer。子 agent 需要审批时会冒泡到父级 DecisionBar，父 row 显示 `needs <tool>`，run status 显示 `Waiting subagent approval`。

并行 subagents 现在收敛到多个后台 `Agent(..., background=true)`。本地代码库并行探索使用 `Agent(agent="explore", background=true)`；外部资料深度调研使用 `Agent(agent="research", background=true)`。`/parallel research [task_id ...] [--max N] [--focus TEXT]` 会提示模型批量启动后台 worker，然后用 `SendMessage(wait=true)` join；旧的 `spawn_parallel_subagents` 不再暴露为模型工具。

每轮模型调用前，主 agent 会看到一段轻量 `Available subagents` 列表，只包含 agent 名称、description、权限模式、隔离策略、来源类型和工具摘要，不注入自定义 agent 的完整 prompt；同时还会看到一段 `Background subagents` 快照，列出 running/waiting worker 和最近完成的 result refs。这个快照是后台 worker 状态的 source of truth：主 agent 不应该通过 `read_file agents/.../result.json`、扫描 `agents/` 目录或 shell `sleep/find/ls` 循环来轮询完成情况；正式等待/读取机制是 `SendMessage(agent_id=..., wait=true)`，需要查看精确 artifact 时用 `read_artifact(result_ref)`。

传入 `task_id` 时，子 agent 会把对应 task 标为 `in_progress` 并写入 `type=agent` evidence；成功返回不会直接 `completed`，最终完成仍由父 run 根据 compact result、`result.json`、acceptance criteria 和显式验证结果判断。子 agent 自己也会按上下文预算触发 compaction，避免长日志、搜索结果或多轮探索把子上下文撑爆。第一版不做嵌套 agent、写入型并行、跨进程后台执行或跨 run 自动调度。

## Git Worktree Sandbox 和 Undo

AgentLab 的写入主流程不再先改主 workspace 再靠 checkpoint 回滚。每个 agent run 第一次遇到写工具或需要确认的可变 shell 时，会基于当前有效 `HEAD` 创建 detached git worktree：

```text
.agentlab/worktrees/<session_id>/<run_id>/
```

后续写入、可变 shell 和已经 active 的只读工具都在 sandbox 中运行。这样模型能读到自己刚改过的内容，但主 workspace 在最终 apply 前保持不变。

最终处理规则：

- `default` / `acceptEdits`：展示最终 unified diff，用户确认后才 apply。
- `auto`：自动 apply；如果配置了 `sandbox_verify_commands`，先在 sandbox 内验证，失败则转人工确认。
- `plan`：不创建 sandbox，不允许写工具；白名单探索 shell 仍在主 workspace 执行。

apply 前会做第二阶段冲突检测：如果 sandbox 最终改动的同路径在主 workspace 中已经 dirty 或 untracked，就拒绝 apply，避免覆盖用户后续改动。apply 成功后写入 `.agentlab/sessions/<session_id>/apply-transactions/<tx_id>.json`，记录每个文件的 before/after 内容、存在状态和 hash。`/undo latest` 只撤销这些 apply transaction；如果当前文件已经不等于 transaction 的 after hash，会拒绝 undo，避免覆盖用户后来手动改的内容。

注意：worktree sandbox 隔离的是“写入落点”和“最终确认”，不是进程权限。`run_shell` 另有 macOS Seatbelt OS sandbox，网络默认审批、限制写入并拒绝读取常见凭据；权限判断、path guard、protected path review 仍然是必要边界。

如果 workspace 是还没有任何 commit 的 git 仓库，写文件工具仍会失败并提示缺少有效 `HEAD`；`run_shell` 会降级为只使用 OS sandbox 在主 workspace 中运行，并在工具 metadata 里标记 `worktree_sandbox_degraded`，避免简单 shell 检查因为 worktree 初始化失败而反复重试。

更完整的设计说明见 `notes/16-Git-Worktree-Sandbox设计.md`；结构化 diff 字段、审阅交互和 session 边界见 `notes/29-结构化Diff审阅设计.md`。

## 上下文压缩

AgentLab 把上下文分成三层：

- 完整 transcript：所有 `message`、runtime event、task event、plan event 和 compaction event 继续 append-only 写入 `transcript.jsonl`，便于恢复、调试和面试讲解。
- 活跃 prompt window：发给模型的窗口只包含 system/project context、任务快照、active approved plan 全文、最新 anchored compaction summary 和 token budget 内的 recent tail。
- compaction boundary：`/compact`、自动 pre-model、post-tool budget gate 或 context overflow retry 写入 `compaction` event，记录策略、phase、trigger、source/retained message id、before/after token、target/window、可展示 summary、recent tail、usage、warning 和 provider opaque state。

这样设计是为了避免“压缩=删除历史”。旧历史仍可追溯，但模型窗口保持可控。大工具输出会先 spill 到 `tool-results/`，transcript 和活跃窗口只保留 hash、行数、文件元数据和说明，并重新计算 token 估算；新会话的模型侧读取入口统一为 `read_artifact`，旧的 `read_tool_result` 只作为 legacy spill helper 保留。

默认预算不是旧的 `120_000 chars ~= 30k tokens`，而是 token-native：`model_context_window_tokens=200_000`，`compact_trigger_ratio=0.70`，`compact_target_tokens=40_000`，`recent_tail_tokens=8_000`，单条 model-visible item 默认最多 `10_000 tokens`。`context_window_chars` 仍作为兼容 alias 保留，显式传入时才按 `chars // 4` 旧逻辑计算。

摘要采用 anchored summary：重复压缩会把上一次 summary 和本次被压缩的 active history 合并，固定保留目标、active approved plan 摘要、约束、进度、关键决策、相关文件、测试结果、阻塞点和下一步。TUI 会渲染 `Context compacted 140k -> 40k` 这类块，`/compact list` 可以列出历史压缩，`/compact show latest` 可以恢复查看完整 Markdown summary。

Provider 抽象预留了原生压缩接口；默认 DeepSeek 路线优先用模型生成摘要，失败时回退本地结构化摘要。未来 OpenAI Responses 或 Anthropic context editing 可以把 opaque compaction item 原样存回 session。

## 开发

运行测试：

```bash
uv run pytest -q
```

验证 CLI：

```bash
uv run agentlab --help
uv run agentlab-eval --help
```

当前测试覆盖：

- 权限模式和路径保护。
- 工具参数校验、文件工具行为、MCP discovery/call 和任务状态工具。
- agent loop 的多轮工具调用、审批和拒绝路径、plan mode 提问/审批/切模式、stream fallback、审批记忆、post-tool 压缩和 context overflow 压缩后重试。
- verification gate 的跳过/继续、RunVerifier 的完成/继续/需要输入/阻塞、预算暂停和异常 fallback。
- 结构化 diff 的新建、覆盖、替换、移动、多 hunk、无末尾换行和失败场景；连续 sandbox 编辑的 preview 基准与最终 sandbox apply。
- TUI prompt 提交、模式切换、slash command、固定 DecisionBar 审批 Approve / Reject / Tell Agent、最终 sandbox diff 确认、计划卡片、diff、streaming delta、Todos transcript block、transient TaskDock/SubagentDock、ActivityPanel、subagent compact row、child-session detail、artifact polling 聚合、`/clear`、`/plan`、`/compact`、`/compact list/show`、`/undo`、legacy `/rewind`、`/agents`、`/mcp`、session 恢复。
- 鼠标滚动、键盘滚动、auto-follow、紧凑消息和工具折叠状态。
- apply transaction undo、legacy checkpoint restore / rewind、task event、expanded compaction payload、压缩后新消息保留、`Agent` / `SendMessage`、并行 subagent 事件转发和后台 worker 快照展示。
- Eval Harness 的 manifest/case 校验、fixture Git 隔离、脚本审批、verifier 失败边界、headless run、报告写入和 TUI 自动启动/完成回调；真实 provider 场景由 `agentlab-eval` 手工或发布前运行，不进入 pytest。

## 后续路线

后续未实现能力集中记录在 `future/`，不和 `notes/` 下的已实现设计说明混放。重点包括：

- provider 精确 tokenizer、真实成本聚合和 rate limit 展示。
- 更完整的 time travel 体验：当前 `/undo` 能撤销 apply transaction，legacy `/rewind` 能恢复旧 checkpoint/conversation，但还没有多 transaction 浏览和可视化历史。
- Transcript mode：搜索、复制友好视图、跳转 user/assistant/tool block。
- MCP OAuth/resources/prompts/channels、hooks 配置、subagents 和 command palette 增强。
- 可配置 statusline、theme editor、context/cost/token 统计。

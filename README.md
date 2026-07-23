# AgentLab

AgentLab 是一个用 Python 实现的终端编码代理。核心工作流参考 Claude Code，TUI V2 参考 Kimi Code 当前可观察的布局和交互：fullscreen transcript、原位流式步骤、composer replacement、输入队列、steer、两行 footer 和轻量 gutter。项目保留 AgentLab 品牌，不复制 Kimi 的名称、logo 或后端产品能力。

项目定位是学习型和展示型：代码规模足够小，可以完整讲清楚 agent loop、工具系统、权限控制、session 和 TUI 渲染；架构又保留了 provider、tool、hooks、MCP、subagent 等后续扩展入口。

## 当前能力

- Textual fullscreen TUI：固定顺序是 Transcript、Live activity、Task pane、Queued messages、Composer slot、Agent Panel、两行 footer。Transcript 占满下方 chrome 之外的剩余空间，composer 和 footer 始终贴在终端底部；审批、问题、Plan review 和 sandbox apply 会替换编辑器，结束后恢复原草稿和焦点。
- Kimi Code/Claude Code 风格 transcript：thinking、assistant 和 tool call 使用由 run/model-call/tool-call 派生的稳定 entry id，在原位置持续更新。模型 delta 每 50ms 合并，工具参数/进度每 100ms 合并；同一步多个读取工具形成默认折叠的 Read Group，多个 Agent/SendMessage 只作视觉上的 Agent Group 折叠，不是 subagent 的运行时 fan-in。完成的 thinking 默认显示 `Thought for Ns` 摘要，成功 tool 默认只显示语义化动作、关键参数和统计，错误保留有界诊断；`Ctrl+O` 或鼠标点击才展开 thinking 原文、格式化参数和结果。用户消息用 `✨`、assistant 用 `●`，thinking、tool 和错误使用统一的语义 marker 与有界预览。
- 运行状态语义化：Live activity 根据 runtime event 显示 `Preparing context...`、`Waiting for model...`、`Writing response...` 和工具专属的进行式状态；Task pane 只显示任务，Agent Panel 是活跃子 agent 的唯一实时入口。状态只来自已知事件和已校验的工具参数，不猜测模型正文，也不使用随机动词。
- TUI V2 状态边界：`AgentLabRuntime -> event adapter -> pure AppState reducer -> keyed widgets`。Textual 组件不直接访问 agent、provider、session、MCP 或 sandbox；`AppState` 也不保存 widget 和 asyncio Future。
- Transcript 窗口：新 session 的完整投影保留在内存，默认只挂载最近 15 轮；滚到顶部继续加载旧轮次。最近 30 个完成步骤保持原顺序，更早的连续 thinking/tool 步骤收进 `STEP_SUMMARY`，摘要显示思考次数和工具数，点击或 `Ctrl+O` 可恢复展开。
- 输入队列与 steer：busy 时普通提交进入 FIFO，每次 run 结束只取一个；`Ctrl+S` 把队列中的非 shell 输入和当前草稿写入活跃 run 的 steer 审计流，`!` shell 项始终留在队列里按原顺序执行。
- DecisionBroker：tool approval、question、Plan review 和 sandbox review 跨类型按到达顺序串行展示；切换 session 或退出时给每个请求返回对应的取消结果，不把悬空 Future 留给 core。
- Slash command 与文件补全：输入 `/` 展示命令补全，输入 `@` 展示 workspace 文件；`@"path with space.md"` 支持带空格路径，最多展开 5 个文件、每个 80KB，并统一经过 workspace path guard。
- 权限模式快捷键对齐 Claude Code：普通 session 循环 `default -> acceptEdits -> plan -> auto -> default`；经 `--dangerously-skip-permissions` 和二次确认授权的 session 则循环 `default -> acceptEdits -> plan -> bypassPermissions -> auto -> default`。`dontAsk` 不进入循环，`ask` 是 `default` 的兼容别名。底栏使用 Claude Code 同款的模式符号、英文状态文案和紫/青绿/黄/红语义色。
- 主题和外部编辑器：`/theme auto|dark|light`、`/editor COMMAND`、`/config` 写入 `~/.agentlab/tui.toml`。`auto` 优先用 OSC 11 判断终端背景，250ms 后回退 `COLORFGBG`，最后回退 dark；`Ctrl+G` 用 `$VISUAL`、`$EDITOR` 或配置命令编辑 Markdown 草稿。

TUI 分层与交互取舍见 `notes/04-TUI-交互层.md`；in-process 子代理面板与会话切换见 `notes/33-In-process子代理面板与会话切换设计.md`；queue、steer、compaction、预算和取消边界见 `notes/30-输入队列与Steer设计.md`。
- Plan Mode V2：`plan` 模式下先只读探索，必要时用选项向用户提问，完成后用结构化计划卡片等待批准、继续规划或取消；计划同时写入 session 的 `plans.json` 当前快照和可编辑 Markdown artifact。
- Diff 审阅：写工具在审批前生成结构化 unified diff；`Ctrl+E` 或 `/diff` 打开最新 DiffScreen，审批面板内优先查看当前 sandbox diff。最终 sandbox diff 使用同一套数据，`auto` apply 后也能回看本轮改动。
- 选择性目标驱动 Agent loop：简单问答和一次性工具任务自然收尾；已批准 plan、显式 verifier continuation 或 `verification_mode=always` 才进入 verification，预算用尽会暂停而不是直接失败。
- 内置工具：`read_file`、`read_tool_result`、`read_artifact`、`list_dir`、`search_text`、`glob_files`、`web_search`、`web_fetch`、`edit_file`、`apply_patch`、`write_file`、`run_shell`、`Agent`、`SendMessage`、`apply_agent_candidate`、`ask_user_question`、`propose_plan`、`task_create`、`task_update`、`task_list`、`task_get`。
- Task List：复杂任务可维护 structured task ledger，状态收敛为 `pending/in_progress/completed/cancelled`，写入 session 并投影到 Task pane；全部完成后不再占高度。Task 是计划和进度账本，不是 DAG workflow、后台 scheduler 或 stop gate。
- 会话持久化：每个新 session 带 `session.json` schema v3，`transcript.jsonl` 保存 append-only 消息、runtime event、预算 checkpoint、steer queued/drained 审计和 compaction 边界。v2 及更早 session 在列表中标为 Legacy，不做兼容恢复；原 transcript 路径仍可只读查看。
- Eval Harness：独立的 `agentlab-eval` 用真实 provider 在隔离 fixture 中跑可复现评测，不进入日常 `pytest`。基础 suite 覆盖 bugfix + verification、带 stderr/回退组合的测试命令、plan 到多文件执行、权限拒绝后的恢复；每次 attempt 保存 session、sandbox diff、verifier 输出、结构化指标和最终报告到 `.agentlab/evals/runs/`。
- 快捷输入：`!cmd` 直接走同一套 shell 工具审批、OS sandbox 和 worktree apply 链路；`@path` 将文件内容注入 prompt。
- Token-native 上下文预算：DeepSeek v4 默认有效窗口 `800k tokens`，保留 provider `1M` 上限的安全余量；请求估算包含工具 schema 和 tool arguments，自动压缩在 80% 触发并以 280k 为目标。
- 长任务预算：主循环默认最多 `120` 次调用，每 `40` 次检查一次成功工具/任务证据，最多自动续跑两段；辅助 verifier/compaction 调用另记账且默认最多 24 次，工具步骤总上限仍为 240。
- 智能压缩和可见 compaction：`/compact`、post-tool budget gate 和 context overflow retry 都会写入 compaction boundary；完整 transcript 留在 JSONL，TUI 会在处理过程区显示可展开阅读的压缩摘要。
- macOS Shell OS sandbox：`run_shell` 默认通过 `sandbox-exec` 运行，清理敏感环境变量、网络默认审批、拒绝读常见凭据，并限制写入范围；命令默认超时 120s、最大 600s，长输出只给模型 preview，完整内容落到 `tool-results/`。
- 文件读取边界：`read_file` 小文件直接返回，大文件按 `offset_line/limit_lines` 分页，默认每页最多 2000 行，二进制文件直接拒绝。
- 文件变更边界：`apply_patch` 支持一次校验并应用多个文件的新增、修改、删除和移动；任意 hunk 失败时整次变更不落盘。`batch_replace` 已移除，`write_file` 和 `edit_file` 保留用于整文件写入及单文件精确替换。
- Git worktree sandbox：写工具和可变 shell 先在 `.agentlab/worktrees/<session>/<run>/` 中修改，最终 diff 通过后才 apply 回主 workspace。
- `/undo` 支持撤销最近一次 apply transaction；legacy `/rewind` 只服务旧 checkpoint session。
- 状态栏显示当前 active context、主/辅助模型调用、自动续跑次数和最近 checkpoint 状态。
- Claude Code 风格 subagent：`explore` 做快速本地只读探索，`plan` 做只读规划，`research` 是外部资料便利 profile，`general-purpose` 是独立上下文、独立 worktree 的通用执行 agent；支持 `.agentlab/agents/*.md` 项目级自定义 agent。内置 profile 没有默认 turn/tool 配额，显式设置配额时会保留一轮无工具的 `partial` handoff；上下文压缩、单调用超时、用户取消和重复失败保护仍始终生效。普通 `Agent` 默认同步等待，只有 `background=true` 或 custom profile 明确声明时才后台运行；后台 worker 独立完成后进入 500ms 合并通知，由空闲主会话处理，不建立自动 fan-in。child 有独立 transcript、进度、权限状态和结构化 handoff。`ok`/`partial` 都是正常完成，`paused` 可通过 `SendMessage` 沿用同一 transcript 恢复，只有确实需要父级或用户动作时才是 `blocked`。DeepSeek 的 DSML 工具调用会先转成标准 tool call，协议不合法时不会泄漏到 transcript。后台权限请求和 auto-classifier 的不确定结论进入父会话 DecisionBroker，不因后台身份直接 fail-closed。
- Web 调研 V2：`web_search` / `web_fetch` 是稳定的产品接口，搜索使用 MCP 内部 provider 链，默认按 Tavily、Firecrawl、Exa、Brave、SerpApi 回退但不向模型暴露裸 MCP。Firecrawl 提供 keyless 的限流 search；其余 provider 使用各自免费层或试用 credits 的 API key。只要任一 provider 可用就注册 `web_search`；配额、限流、超时、能力不匹配或单 provider 不可用时自动尝试下一项，并把 `provider_attempts` 留在结果中。全部 provider 失败会作为普通工具错误交给 research 基于已有证据返回 `partial`；完全没有可用 provider 时才明确阻塞并要求配置。首次访问一个公网 hostname 会明确请求确认，普通同意会把这个精确 hostname 写入用户级 `~/.agentlab/config.toml` 的 `[web] allow_hosts`；localhost、IP、私网/DNS 私网解析和跨域跳转绕过永远拒绝。网页全文进入 session artifact，长页可带 `prompt` 做一次无工具定向摘要。多来源调研仍优先派 `Agent(agent="research")`，其 hostname 确认会穿透到父会话。
- MCP 集成：读取 `~/.agentlab/mcp.json`、workspace `.mcp.json` 和 legacy `.agentlab/mcp.json`，支持 stdio 和 Streamable HTTP server；模型每轮都能看到当前 MCP server 摘要，可按需 discovery 并调用非内部的 `mcp__server__tool`，read-only/safe 工具自动执行，外部副作用工具走审批。

以下入口仍然是占位或后续增强：hooks 配置、状态栏脚本、provider 精确 tokenizer/rate limit、跨进程后台 supervisor 和 Dynamic Workflow。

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
/theme [auto|dark|light]
/editor [command|clear]
/config [theme|editor] [value]
/exit
```

占位命令也会出现在菜单里，便于后续扩展时不推翻 TUI 结构：

```text
/memory
/hooks
/statusline
```

快捷输入：

```text
!pytest
!git status
帮我解释 @agentlab/core/agent.py
比较 @"docs/old design.md" 和 @README.md
```

快捷键：

- `Enter`：提交；`Shift+Enter` / `Ctrl+J`：换行。
- `Ctrl+G`：用外部编辑器编辑当前草稿，命令来自 `/editor`、`$VISUAL` 或 `$EDITOR`。
- `Ctrl+O`：统一切换 thinking、tool output、group 和 compaction 的 verbose 详情；默认 thinking 和 tool 只显示摘要。
- `Ctrl+S`：把所有非 shell 队列项和当前草稿 steer 到活跃 run。
- `Up`：编辑器为空时取回最近一个 queued message 继续编辑。
- `Ctrl+T`：展开或折叠 Task pane。
- `Ctrl+-`：执行 `/undo latest`。
- `Ctrl+E`：打开最新 diff；在 sandbox 审批中优先看当前 diff。
- `Ctrl+X`：打开最近一个 subagent 的 child-session detail。
- `Ctrl+B`：显示或隐藏 Task pane。
- `Shift+Tab`：循环权限模式。
- `Esc`：先关闭补全或当前局部交互；普通 busy 状态在短时间内按两次才中断。
- `Ctrl+C`：取消活跃 run；空闲时退出。
- `Ctrl+D`：编辑器为空时退出，busy 时取消。
- 鼠标滚轮/触控板：滚动 transcript；到顶时每次多挂载 15 轮历史。
- 鼠标选中 transcript 文本：自动复制到系统剪切板。

## 权限模式

- `default`：默认审批模式。只读工具直接执行；写文件、session mutation、未知/可变 shell、网络 shell 和外部副作用工具需要确认。旧值 `ask` 会在读取时归一成 `default`。
- `acceptEdits`：普通 workspace 文件编辑直接执行；`mkdir/touch/mv/cp/rm/rmdir/sed -i` 这类简单工作区文件 shell 在 sandbox/worktree 保护下可自动执行；protected path、安装、迁移、网络和外部副作用仍需确认。
- `plan`：暴露 workspace 读工具、只读 shell、`ask_user_question`、`propose_plan`、任务读取工具、plan-safe MCP，以及只允许写 session plan markdown 的写工具；普通文件编辑、`Agent` / `SendMessage`、`task_create/update`、外部副作用会被 `blocked_by_mode`，不会弹审批。
- `auto`：只读和普通 workspace 编辑自动执行；shell 写入/格式化走本地规则 reviewer 和 sandbox；安装、迁移、网络、外部 MCP 副作用和 protected path 升级用户审批。它不是完全访问模式。
- `dontAsk`：只执行只读工具和显式 allow 规则；任何本来需要 prompt 的动作直接阻断，不打开审批 UI。
- `bypassPermissions`：仅能通过 `uv run agentlab --permission-mode bypassPermissions --dangerously-skip-permissions` 启动，并在启动时二次确认；只对当前 session 有效。它跳过普通审批，但仍不能绕过 protected path、危险 shell、私网/SSRF、managed deny 和 sandbox 网络拒绝。

用户侧权限规则对齐 Claude Code 的 `Tool(specifier)` 形式，而不是把内部 capability 暴露给配置。v1 支持 `Read(path)`、`Edit(path)`、`Bash(command-prefix)`、`mcp__server`、`mcp__server__*`、`mcp__server__tool` 和 `Agent(name)`；优先级固定为 `deny -> ask -> allow -> mode fallback`。内部实现仍会给工具声明 `read_workspace`、`write_workspace`、`run_shell`、`network`、`external_side_effect`、`session_mutation`、`subagent`、`dangerous` 等 capability，方便模式 fallback、protected path、MCP 和 sandbox 策略复用。

所有工具参数都通过 Pydantic 校验。写入路径必须位于当前 workspace；读取还可以访问 `permissions.additionalDirectories` 中显式声明的目录。`.git`、`.agentlab`、`.mcp.json`、`.claude*`、`.env*`、私钥和 `*.pem` / `*.key` 不会被自动批准编辑。

权限判断内部区分 `allow`、`review_required`、`hard_deny`、`blocked_by_mode` 和 `blocked_by_sandbox`。每个结果带规则来源、mode、调用者和 sandbox metadata。`auto` 对快路径之外的动作会调用当前 provider 的无工具 classifier；超时、无效 JSON 或不可用时交互会话转人工审核，后台/`dontAsk` 会 fail-closed。

`run_shell` 要求模型提供 `command`、`purpose` 和 `expected_effect`。approval composer panel 会展示命令和参数；除了 Approve / Always / Reject，也可以填写 guidance 让 agent 换方案。

权限与 shell sandbox 只读取 AgentLab 自己的 JSON settings，不读取或写入 `.claude/**`。优先级为 `~/.agentlab/settings.json`、`<workspace>/.agentlab/settings.json`、`<workspace>/.agentlab/settings.local.json`，可选的 `AGENTLAB_MANAGED_SETTINGS` 拥有最高约束力。旧 TOML shell 配置属于 legacy，不再作为运行时权威来源。

```json
{
  "permissions": {
    "allow": ["Bash(pytest)", "Edit(src/**)"],
    "ask": ["Bash(npm install*)"],
    "deny": ["Edit(.env*)"],
    "defaultMode": "default",
    "additionalDirectories": ["../shared-docs"]
  },
  "sandbox": {
    "backend": "auto",
    "networkPolicy": "ask",
    "autoAllowBashIfSandboxed": true
  }
}
```

macOS 使用 Seatbelt；非 macOS 或缺少 `sandbox-exec` 时，需要 OS sandbox 的 shell 命令会拒绝执行。完整设计和字段取舍见 `notes/32-Claude-Code风格权限上下文与委派授权设计.md`。

## MCP 配置

MCP server 可以放在全局 `~/.agentlab/mcp.json`，也可以放在 workspace 根目录的 `.mcp.json`。全局配置适合 Playwright、Tavily、Firecrawl、Exa、Brave、SerpApi、GitHub 这类常用服务，这样从任意目录启动 `agentlab` 都能用；workspace `.mcp.json` 兼容 Claude Code 的项目共享格式，适合项目专属 server，且同名 server 会整条覆盖全局配置。旧的 `.agentlab/mcp.json` 仍会读取，但只作为 legacy/local 兼容路径，并会提示迁移到 `.mcp.json`。AgentLab 不读取 Claude Code 的 `~/.claude.json`，避免误碰 Claude 的 OAuth、缓存和私人状态。注意：这些搜索 server 都是 `web_search` 的内部后端；它们的裸 MCP 工具以及以它们为 server 的 `mcp_call_tool` 都不会作为 agent 可调用工具暴露。需要搜索或读取网页时用 `web_search` / `web_fetch`。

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
    subagent.py        subagent definition、权限收窄、候选 diff 和后台 supervisor
    shell_service.py   用户 !command 的直接 shell service
    tool_executor.py   工具执行和权限前置
  tui/
    app.py             Textual App 装配、快捷键和 slash command handler
    runtime.py         TUI 与 core/session/provider/MCP 的唯一边界
    state.py           不含 widget/Future 的纯数据 AppState
    events.py          runtime event 规范化、stable id 和 reducer
    controllers.py     streaming 批处理、输入队列和 steer
    decisions.py       跨类型 FIFO DecisionBroker
    components.py      transcript/activity/workspace/composer/footer 组件
    renderers.py       registry-driven tool presentation
    mentions.py        @file 解析、path guard 和 prompt 扩展
    config.py          主题探测及 ~/.agentlab/tui.toml
    screens.py         DiffScreen 和 SubagentScreen
  providers/           模型 provider 抽象和 DeepSeek 实现
  tools/               工具注册表、文件/shell 工具、计划工具和任务状态工具
  mcp/                 MCP 配置解析、客户端管理和工具发现
  permissions.py       权限上下文、规则来源、模式、shell policy 和路径保护
  permission_settings.py 独立 settings.json 读取/写入
  shell_policy.py      shell 风险分类和权限报告
  shell_runner.py      macOS Seatbelt shell runner
  session.py           schema v2 manifest、transcript、steer、task、apply transaction 和 checkpoint
  hooks.py             后续扩展用 hook 协议占位
```

核心边界：

- `LLMProvider.stream()` 是主接口；`complete()` 作为非 streaming、摘要生成或回退路径。
- provider 把厂商字段规范化为 `content_delta`、`thinking_delta`、有界 `tool_call_delta` 和最终 `message_done`；agent loop 不解析 DeepSeek 专用字段。
- TUI 只能通过 `AgentLabRuntime` 调 core；组件只读取 `AppState` 并发消息，不持有 agent/session/provider/MCP。
- `LLMProvider.model_context_profile()` 返回 provider 最大窗口、AgentLab 有效窗口和最大输出限制；`count_tokens()` 和 `compact_context()` 是 provider 可选扩展点。
- `CodingAgent` 负责模型循环、权限判断、审批、结构化事件发送和工具结果回填。
- `VerificationGate` 负责判断一次候选收尾是否需要验收；`RunVerifier` 只在持久目标场景做无工具验证，决定完成、继续、需要用户输入或暂停阻塞。
- `ToolExecutor` 负责批量工具调度、worktree sandbox 启动、审批记忆和读工具并发/写工具串行。
- `ToolRegistry` 负责工具 schema、参数校验和执行分发；MCP discovery 后会把非内部外部工具映射成 `mcp__server__tool` schema，plan 模式只暴露 safe/read-only，执行模式下非 safe 工具走审批。Tavily、Firecrawl、Exa、Brave、SerpApi 这类 internal provider 不进入模型 schema，只供 `web_search` 内部调用。
- TUI 只处理交互展示：输入、模式切换、slash command、审批、Plan、diff 和 transcript 更新；运行事件先经过 adapter/reducer，tool renderer registry 再决定工具的摘要、详情和语义色。
- `SessionStore` 负责 append-only event log、任务快照、plan 快照和 Markdown artifact、compaction boundary、apply transaction、`/undo` 和 legacy checkpoint/rewind。
- `ContextManager` 把完整 transcript、任务快照、active approved plan、活跃 prompt window 和项目指令文件分开；项目指令、任务状态和计划状态每轮重新注入，不进入压缩摘要。
- 提示词工程采用分层装配：主 agent 保持短系统提示词，项目规则、subagent snapshot、Task List、Active Approved Plan、compaction summary 和 recent tail 每轮动态注入；subagent、verifier 和 compaction summary 各自使用专门 prompt，避免把所有控制逻辑堆进一段巨型 system prompt。详见 `notes/20-✅提示词工程设计.md` 和 `notes/24-Claude-Code风格Subagent底座设计.md`。

## 结构化事件

Agent loop 会发送结构化 runtime event，TUI 根据 `run_id` 和 `tool_call_id` 更新同一个 run block。持久化到主 session 的常见事件包括：

```text
run_started
model_started
thinking_delta
thinking_message
assistant_delta
assistant_message
assistant_progress
verification_started
verification_finished
verification_skipped
run_continued
tool_requested
tool_call_delta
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
agent_blocked
agent_paused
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
steer_drained
```

这些 runtime event 是 TUI 恢复结构化 transcript 的主要来源。`thinking_delta` 和 `tool_call_delta` 是有界的瞬时事件，结束后分别由 `thinking_message` 和 `tool_requested` 结算可重放状态。steer 的 queued/drained 状态另外写成 append-only `steer_event` 审计记录。subagent 内部 progress 写入子 session，不再全量落进主 session runtime event。

## Plan artifact

计划不是只存在 assistant 消息里的 markdown。`propose_plan` 会先写 `plan_event` 审计账本，再维护 session 内的 `plans/plans.json` 当前快照，并把正文落到 `plans/<plan_id>.md`。用户可以用 `/plan show` 查看当前计划状态，用 `/plan open` 拿到 Markdown 文件路径后自行编辑；下一轮模型调用或 resume 前，AgentLab 会检测文件 hash，发现改动就追加 `source=user_edit` 的 `plan_event` 并更新快照。

`ContextManager` 每轮注入的是 active approved plan 全文，而不是从聊天历史猜计划，也不再只截取计划开头。这样 compaction 可以压缩旧对话，但不会把当前 approved plan、Validation 和 Done When 压没。批准计划后会向模型追加执行阶段 reminder，后续 `task_create` 默认带上 active `plan_id`，让 Task List 负责展示执行进度；run-level verifier 会以 session 内 active approved plan 作为验收契约，不由 task 状态强制触发。

## 任务列表和 subagent

任务列表不是从 assistant 的 markdown checkbox 解析出来的 UI 装饰，而是 agent loop 可读写的后端 Task List。模型通过 `task_create`、`task_update`、`task_list` 和 `task_get` 更新或读取状态；`SessionStore` 把每次变化追加为 `task_event`，同时维护 session 内的 `tasks.json` 当前快照；`ContextManager` 每轮注入精简 task list snapshot；TUI 只负责展示同一份状态。

Task List 支持 `pending`、`in_progress`、`completed`、`cancelled` 四种状态。`task_create` 默认创建 `pending`；模型真正开始处理某项时用 `task_update(status=in_progress)` 标记，完成时标 `completed`，不再需要时标 `cancelled`。同一时间仍只允许一个 main-owned task 处于 `in_progress`，避免主线进度混乱；但 pending 或历史 in_progress task 不会阻止用户插话、普通聊天或当前 run 自然结束。`depends_on`、`blocks`、`verify_commands`、`evidence` 等字段保留为展示、恢复和未来 workflow 元数据，本轮不做 DAG 自动解锁或命令验收。

Task 可以带 `execution_hint`、`workspace_scope` 和 `parallel_group`。这些字段只帮助主 agent 判断“主线串行、只读 subagent、未来隔离写入或并行分组”，不会自动启动后台 worker，也不会把每个 task 默认派给子 agent。当前状态始终以 session 目录中的 `tasks.json` 为准；聊天历史被 compaction 后，主 agent 仍会在每轮上下文里看到精简 task snapshot。

`Agent(...)` 会启动一个 fresh context 的独立 subagent。`explore` 只做本地代码探索，`research` 只做外部资料，`plan` 保持只读规划；`general-purpose` 继承父会话当前可见的工具池和权限边界，并在独立 worktree 中执行混合调研或代码改动。custom agent 未写 `tools` 也继承这套工具池，写了 `tools` 时才收窄为 allowlist。child 从父 `PermissionContext` 派生规则、路径范围、网络和 sandbox 上限，profile 只能继续收窄，不能提权。写入 child 的完整 transcript、`result.json` 和 `sandbox-candidate.json` 都写到 `agents/<agent_id>/`；父级用 `apply_agent_candidate(agent_id)` 重读 candidate 的最终 diff，经同一个 sandbox review 后才 apply 到主 workspace。

`web_search` 和 `web_fetch` 是 AgentLab 原生 Web 接口。搜索层有 schema 能力协商的 provider chain，默认配置是 `[web.search] providers = ["tavily", "firecrawl", "exa", "brave", "serpapi"]`；旧的单值 `provider = "tavily"` 仍会读取为单元素链，并给出迁移诊断。`.env` 可填写 `TAVILY_API_KEY`、`EXA_API_KEY`、`BRAVE_API_KEY`、`FIRECRAWL_API_KEY`、`SERPAPI_API_KEY`；Firecrawl 的官方 MCP 还提供 keyless、限流的 search。模型只看到 `max_results`、`search_type`、`livecrawl`、`max_context_chars`，显式请求未支持选项会返回 `web_option_unsupported`，不会静默忽略。链中任一 provider 可用就暴露 schema；失败会继续尝试后项，并在 metadata/handoff 记录 `provider_attempts` 和 `failed_sources`。抓取层是 DNS 固定、逐跳校验的异步 HTTP 客户端：只接受公网 hostname，每一跳重新解析并拒绝所有非公网 IPv4/IPv6；跨 hostname 跳转必须先单独获批。`web_fetch(prompt=...)` 对超过 preview 阈值的页面最多额外调用一次当前模型做定向摘要，失败时回退确定性正文 preview，完整正文始终进入 artifact。Web 成本由单次上限、上下文压缩、超时和重复失败保护控制；旧的 Web 次数预算字段已删除。详见 `notes/31-Web调研V2重构.md`。

`Agent` 默认在父工具调用内同步等待；传 `background=true` 或使用明确标记为后台的 custom profile 时，才作为当前 TUI 进程内的独立 worker 启动。后台启动立即返回 `agent_id`、`transcript_ref`、`result_ref`；worker 后续状态写入 `agents.json`，完成后写 `result.json`、task evidence，并在 500ms 合并窗口后向空闲主会话投递一次内部 completion notification。该通知不是伪造用户消息：它带 compact handoff 和仍活跃 worker 列表，主 agent 因此不会把尚在运行的 worker 误说成已返回。`ok` 与 `partial` 都映射为 worker `completed`，不会因为 `open_questions` 而失败；`blocked` 是明确需要父级/用户动作，运行时/API 异常才是 `failed`，显式预算、循环保护或退出中断是可恢复的 `paused`。`SendMessage(agent_id=..., message=...)` 会把新指令写入 child transcript，并在下一次安全模型边界继续；`wait=true` 只等待这个指定 worker。进程内 retained 的 paused、blocked、failed worker 都能从同一 transcript 接收 follow-up，只有取消的 worker 不可恢复。后台 worker 退出 AgentLab 时会标为 `paused`。

TUI 的 Task pane 只在存在未完成 task 时显示。Task 用 `·/✓/×/?` 等紧凑状态标记，`Ctrl+T` 可折叠任务列表，完整列表仍可用 `/tasks` 查询。worker 的运行状态、完成 grace period 和 child transcript 入口全部由 composer 下方的 Agent Panel 承担；面板隐藏不等于销毁 worker 的持久化记录。

多个后台 worker 互不组成运行时 group；谁先完成谁先写 terminal record，接近时间完成的 handoff 会合并成一次 completion notification。主 agent 可以据此继续独立工作、简短汇报或在结果足够时综合，但不会被强制等待全部 worker。composer 下方的 Agent Panel 固定列出 `main` 与可观察 worker；终态行保留短暂 grace period，当前查看的 worker 始终保留到返回 main。空输入框按 `↓` 进入面板，`↑/↓` 在 composer、main 与 child 间移动，`Enter` 切换主/子 transcript，`x` 停止当前 worker，`Esc` 回主会话；子会话普通文本指导 worker，`/` 命令仍由主会话处理。子 agent 需要审批时通过同一个 DecisionBroker 冒泡到父级 composer slot。

并行 subagents 使用同一模型回合中的多个 `Agent(..., background=true)`。本地代码库并行探索使用 `Agent(agent="explore", background=true)`，外部资料调研使用 `Agent(agent="research", background=true)`；它们独立完成并发送通知。只有确实依赖某一项结果时才调用 `SendMessage(wait=true)`，不轮询也不默认等待所有 worker。单个网页 timeout、DNS 或 HTTP 错误进入 child context，research worker 会尝试搜索摘要或替代来源，最终 handoff 用 `partial`、`failed_sources` 和证据缺口表达不完整结果。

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

默认预算不是旧的 `120_000 chars ~= 30k tokens`，而是 token-native：`model_context_window_tokens=800_000`，`compact_trigger_ratio=0.80`，`compact_target_tokens=280_000`，`recent_tail_tokens=24_000`，单条 model-visible item 默认最多 `10_000 tokens`。估算会同时计算工具 schema、tool arguments，并对中文内容保守留余量；stream provider 返回 usage 时会覆盖估算。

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
- TUI V2 覆盖 AppState 纯数据约束、stable entry replay、50/100ms batching、Read/Agent Group、15 轮分页、30 步 summary、queue/steer、DecisionBroker FIFO、quoted mention、主题探测、Runtime facade、direct shell、Textual 提交和原位 widget 更新。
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

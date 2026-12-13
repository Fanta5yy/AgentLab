# AgentLab

**一个用 Python 从零实现的终端 AI 编码代理（Claude Code 风格），跑在你自己的终端里。**

AgentLab 提供一个全屏 Textual TUI：在里面对话、改代码、跑 shell、做计划（Plan）、拆任务（Task）、派发子代理（Subagent）、接入 MCP 工具、做网络调研，并把整个会话可靠地持久化到磁盘，支持随时中断、恢复、压缩上下文。

Agent Loop、工具系统、权限模型、Session 持久化、上下文压缩、Plan/Task、Subagent、MCP、Sandbox —— 每一块都是独立、可读的模块，架构边界清晰，既能直接使用，也适合作为学习或二次开发的参考实现。

---

## 目录

- [核心能力](#核心能力)
- [快速开始](#快速开始)
- [基本用法](#基本用法)
- [斜杠命令](#斜杠命令)
- [工具（Tools）](#工具tools)
- [权限模型](#权限模型)
- [Skills：自定义斜杠工作流](#skills自定义斜杠工作流)
- [Legacy 工作区状态清理](#legacy-工作区状态清理)
- [Plan / Task / Goal / Teams](#plan--task--goal--teams)
- [Session 与上下文压缩](#session-与上下文压缩)
- [MCP 支持](#mcp-支持)
- [项目结构](#项目结构)
- [配置](#配置)
- [Runtime 确定性评测](#runtime-确定性评测)
- [Legacy 自建评测](#legacy-自建评测)
- [SWE-bench Lite 开发集评测](#swe-bench-lite-开发集评测)
- [开发与测试](#开发与测试)
- [许可证](#许可证)

---

## 核心能力

- **全屏终端 UI**：基于 [Textual](https://github.com/Textualize/textual)，包含对话区、任务面板、子代理面板、输入队列、composer，支持 `@path` 引用文件、`!command` 直接跑 shell；连续读文件、搜索、列目录、Web 调研和前台命令会折叠成一行可展开的执行摘要，避免工具流淹没对话。
- **完整的工具集**：文件读写、精确编辑、原子多文件 patch、目录/正则/glob 搜索、shell 执行、Web 搜索与抓取、任务列表、MCP 工具调用等，见下方[工具列表](#工具tools)。
- **分层权限模型**：`default` / `acceptEdits` / `plan` / `auto` 四种模式，配合广泛本地只读、凭据读放开 + 控制路径（`.agentlab`/`.git`）写保护、精确外部写入授权、Shell Sandbox 和 SSRF 防护；权限判定全部集中在一个模块里，不散落在各个工具中。
- **Plan Mode**：先只读探索、写计划文件，经用户确认后再进入可写执行，避免代理边想边改。
- **Task / Goal 状态层**：Task 是带依赖、负责人、原子领取和租约的执行账本；当前会话会自动发现可以开始的任务，按依赖推进，失败后有限重试，并在 worker 崩溃或租约过期后回收。Goal 是跨多轮对话的完成条件，由无工具评估器和每用户输入最多 3 次续跑驱动。预算默认不限制普通交互；仅代码显式配置时暂停，Goal 不会因预算耗尽被标成失败。
- **Subagent（子代理）**：子代理就是负责一小块工作的代理，支持 `subagent_type`、`run_in_background`、`--agent`、恢复代次、嵌套/并发限制和输出安全扫描；写型 agent 在 checkpoint worktree 中运行，父侧通过 `/agents merge|discard` 显式处理改动。`/subtask` 可 fork 当前上下文；Teams 默认关闭。当前子代理仍运行在同一 Python 进程内，不是跨进程守护服务。
- **MCP 客户端**：可接入任意 MCP Server，工具会作为 `mcp__<server>__<tool>` 动态出现在工具列表里。
- **Session v11 持久化**：对话、Task、Plan、Artifact、Transaction、Checkpoint、Subagent、Fork、Team mailbox、Shell Job 和运行账本分层落盘；每个 turn 的 provider attempt、工具步骤、Goal 判断和暂停原因都是可回放事实。v4-v10 会话标记为 legacy，只允许查看、审计和导出，不再继续写入。
- **Claude Code 风格 Bash 运行时**：独立的 sandbox runtime 统一编译有效策略；Tree-sitter 解析复合命令，macOS Seatbelt 限制文件和 socket，带 DNS pinning 的 loopback 代理做 hostname 审批，支持安全 Shell 环境、session cwd、后台 job、违规审计、超时转后台和完整输出 artifact。
- **Claude Code 风格编辑闭环**：主代理直接编辑真实工作区；已有文件必须先完整读取，审批与提交共享一份 mutation plan，并通过内容哈希 CAS、原子替换和可恢复 transaction 防止覆盖外部改动。
- **Claude Code 风格上下文管理**：上下文窗口仍是硬限制，普通运行预算则默认开放。达到有效窗口或 provider 报 context overflow 时调用无工具模型生成接管式摘要；compact、验证、Goal evaluator 和子代理都记录 provider retry/usage。摘要失败不使用本地兜底，连续三次自动失败会打开 circuit breaker。
- **Skills**：用一份 Markdown（`SKILL.md`）就能定义项目级或用户级的自定义斜杠工作流。

---

## 快速开始

依赖 [uv](https://github.com/astral-sh/uv) 管理环境，Python 版本要求 `>=3.11`。

```bash
# 克隆仓库
git clone https://github.com/<your-org>/AgentLab.git
cd AgentLab

# 安装依赖（含测试用的 dev extra）
uv sync --extra dev

# 配置 API Key
首次启动不需要编辑 `.env`：`/model` 会打开带搜索框的全局模型选择器，空搜索显示当前、收藏和最近使用的模型；输入时同时匹配模型 ID、官方 provider 与自定义连接名称。每项都会显示来源，例如 `Official OpenAI` 或 `Custom OpenRouter`。`/providers` 管理 OpenAI、DeepSeek 和多个自定义 Responses 连接；每个连接独立保存名称、Base URL、API key 和模型目录。API key 输入框会明文显示，方便粘贴和核对；保存后仍只写入 `~/.agentlab/credentials.json`（0600），不会写入 session transcript、日志或 session metadata。OpenAI 使用 Platform API key，不读取 Codex/ChatGPT 登录态；默认模型是 `gpt-5.6-terra`。

# 启动
uv run agentlab
```

`.env` 仍支持放在工作区根目录、AgentLab 源码根目录或 `~/.agentlab/.env`，但只作为 CI/旧脚本 fallback；交互式配置优先使用用户级凭据库。

---

## 基本用法

```bash
uv run agentlab                              # 在当前目录以 auto 模式启动
uv run agentlab --cwd /path/to/project       # 指定工作目录
uv run agentlab --model openai/gpt-5.6-terra # 本次启动临时选择 OpenAI 模型
uv run agentlab --model deepseek-v4-flash    # 本次启动临时选择 DeepSeek 模型
uv run agentlab --agent reviewer             # 使用指定 profile 启动整个会话
uv run agentlab --agents .claude/agents/reviewer.md  # 本 session 临时加载 profile（可重复）
uv run agentlab --permission-mode plan       # 以 Plan 模式启动
uv run agentlab --resume <SESSION_ID>        # 恢复指定会话
uv run agentlab --continue                   # 恢复当前工作区最近一次会话
uv run agentlab --debug                      # 在对话流中显示 provider/工具调试信息
uv run agentlab --help                       # 查看全部参数
```

TUI 内的基本交互：

- 直接输入文字 → 发给代理
- `@path/to/file` → 把文件内容注入到当前输入
- `@agent-name PROMPT` → 通过 profile 补全并强制调用指定 `Agent`（profile 来自 `.claude/agents`、`~/.agentlab/agents` 或 `--agents`）
- `!ls -la` → 以独立的直接 shell 权限链路执行命令；输入本身是 sandbox 内本地命令的一次性授权
- `/` → 显示命令和 Skill；`Tab` 只接受补全，唯一或精确匹配且不需要必填参数的命令可直接按一次 `Enter` 执行
- `Shift+Enter`、`Alt+Enter`、`Ctrl+J` 或行尾 `\` 加 `Enter` → 在输入中插入换行
- `Ctrl+R` → 反向搜索当前模式的输入历史；`Tab`/`Esc` 回填，`Enter` 重发
- `Ctrl+S` → stash/恢复草稿，不再把草稿作为 steer 发送
- `?`（空输入）→ 打开 Composer 快捷键帮助；`/vim on|off` → 切换并持久化 Vim 编辑模式
- Diff、rewind、主题、历史搜索、`/resume`、命令选择与 `/btw` → 保留当前 transcript，在底部以内联 Pane 展开；`Esc` 逐层返回或关闭
- `Shift+Tab` → 在权限模式之间循环切换
- `Ctrl+T` → 打开/收起任务面板
- `Ctrl+G` → 唤起外部编辑器编辑当前输入
- `Ctrl+-` → 撤销最近一次 transaction 的代码改动
- `Ctrl+O` → 展开/收起思考、工具和执行流摘要的完整详情；结构化写入 diff 从 60 行扩展到最多 400 行
- 默认执行流会把两段可见 agent 正文之间的 Read/Search/List/Web 和所有 agent 前台 Bash 聚合为一个摘要；审批只是同一 Bash 的生命周期，不会拆出新行。活动摘要下方会短暂显示正在读取的文件、搜索词或命令，完成后自动移除。普通执行错误保留在摘要中并标红、在详情显示原因；拒绝、策略阻塞、取消、写入/transaction、后台任务和子代理保持独立可见。`Ctrl+O` 或点击摘要后，详情会先以灰色 Markdown 显示该段最近一次 thinking，再显示带状态点的语义化工具详情；长输出只保留有限预览。用户直接输入的 `!command` 始终独立。Checkpoint 仅用于 `/rewind`，不作为普通执行日志展示
- `Ctrl+C` → 取消当前运行
- `Esc Esc` → 忙碌时强制中断；空闲空草稿时打开 rewind；有草稿时保存并清空草稿
- `↑/↓`、`Ctrl+P/N` → 先移动多行草稿，到首尾后优先取回可编辑队列，再浏览当前模式的 prompt history
- `Shift+↑/↓` → 选择后台 Agent；`Enter`/`f` 查看详情，`k` 停止选中 Agent

---

## 斜杠命令

在输入框输入 `/` 会弹出命令菜单，按最近使用 / 内置命令 / 项目 Skill / 用户 Skill 分组，方向键选择、`Enter` 确认、`Esc` 回到草稿。

| 命令 | 作用 |
|---|---|
| `/help` | 浏览全部可用命令 |
| `/clear`（`/reset`, `/new`） | 开启新会话（不删除旧会话） |
| `/resume`（`/continue`） | 恢复指定或最近的会话 |
| `/rename TITLE` | 重命名当前会话 |
| `/status` | 查看运行时状态 |
| `/btw [QUESTION]` | 在临时覆盖层中询问旁路问题；不写入主会话或上下文 |
| `/steer MESSAGE` | 向正在运行的 Agent 显式发送 steer |
| `/vim [on\|off]` | 查看或切换 Composer 的 Vim 编辑模式 |
| `/config`（`/settings`） | 打开配置面板；支持 `/config syntax on\|off` 控制 diff 语法高亮 |
| `/model [NAME\|refresh]` | 打开全局模型搜索器；空搜索显示当前、收藏和最近模型，搜索结果标明官方 provider 或自定义连接。`Alt+F` 收藏当前项；`refresh` 只刷新当前 provider/连接 |
| `/providers` | 管理官方 provider 与多个自定义 Responses 连接：创建、重命名、更新 Base URL/API key、刷新目录、手动添加模型和删除 |
| `/effort [off\|minimal\|low\|medium\|high\|xhigh\|max\|auto]` | 按当前模型能力选择推理档位，`auto` 恢复模型默认值 |
| `/theme [absolutely\|gippity\|sesame\|dracula\|moonlit]` | 打开主题选择器或直接切换主题（选择会保存到 `~/.agentlab/tui.toml`） |
| `/permissions`（`/allowed-tools`） | 查看/设置权限模式与规则 |
| `/mcp [refresh\|tools]` | 管理 MCP 连接 |
| `/doctor` | 检查本地配置是否正常 |
| `/plan [show\|open]` | 查看或打开当前 Plan |
| `/goal [CONDITION\|clear]` | 设置、查看或清除当前 session Goal；设置后立即开始一轮 |
| `/context` | 查看当前上下文占用情况 |
| `/compact [list\|show\|FOCUS]` | 触发或查看上下文压缩 |
| `/memory [AGENTS.md]` | 查看/编辑工作区根目录项目指令文件 |
| `/diff` | 打开只读 Diff 审阅器；`Current` 是 `git diff HEAD`，`T1…` 是本会话 transaction run |
| `/init` | 创建或更新项目指令文件 |
| `/tasks` | 查看任务列表和 Shell Jobs |
| `/bashes` | 直接打开 Shell Jobs，可查看输出或停止进程组 |
| `/agents [show\|stop\|run\|resume\|merge\|discard]` | 查看、运行、恢复、停止和处理子代理 |
| `/subtask PROMPT` | fork 当前 active context，后台运行独立 child transcript |
| `/skills [reload]` | 查看/重新加载 Skills |
| `/undo [latest\|ID]` | 撤销某次 apply |
| `/rewind [MESSAGE_OR_CHECKPOINT] [both\|code\|conversation]` | 打开消息 rewind 菜单，或从指定 checkpoint 恢复代码、会话或两者 |
| `/recovery` | 查看并安全处理阻塞写入的 transaction 恢复冲突 |
| `/parallel research ...` | 派发并行调研子代理 |
| `/exit` | 退出 |

`/compact` 的默认流程是 `budget check -> tool-free model handoff summary -> v10 boundary fsync -> source restore`。它在前台以后台 task 执行，不会占住终端事件循环：压缩期间在 transcript 末尾显示一条居中的全宽进度分割线，而不是占用左下 activity 区。轨道的 primary 色段按本地单调时钟估算填满；模型完成后会在 320ms 内补间到 100%，保留 160ms，再原地变为 `Compacted` 分割线，因此不会出现两条状态行。完成行显示压缩前后 token 占有效上下文窗口的比例，颜色跟随 `/theme`；点击该行或 `Ctrl+O` 可查看渲染后的 Markdown 摘要、耗时、释放 token、媒体降级和 restore 统计，而不是倾倒被替换的原始历史。百分比不是 provider 返回的真实完成比例，也不会写入逐帧 transcript。
`/compact list` 列出 full compact，并把旧 session 的 microcompact boundary 标为仅审计的 legacy 记录；`/compact show latest` 显示方向、摘要、projection、token 统计和 restore warning。DeepSeek 的 prefix cache hit/miss 会写入 usage telemetry，但 AgentLab 不实现 Anthropic 专属 cache-edit。

---

## 工具（Tools）

代理可以调用的内置工具，全部使用 Pydantic 校验参数，并且必须经过 workspace 路径守卫和权限判定后才能执行：

| 工具 | 作用 |
|---|---|
| `Read(file_path, offset?, limit?, pages?)` / `Glob(pattern, path?)` / `Grep(pattern, path?, glob?, type?, output_mode?, head_limit?, offset?)` | Claude Code 风格的绝对路径文件读取、递归文件名发现和内容搜索；Read 默认读 2000 行并显示行号，>32MiB 文件用显式 offset/limit 流式分页、同一 range 未变时返回去重 stub、空文件/offset 越界给 system-reminder 提示、拦截 `/dev/zero` 等设备文件；Grep 基于 ripgrep，默认返回前 250 条并用 offset 翻页、`--hidden` 扫描隐藏文件（排除 VCS 与 `.agentlab` 目录）、dash 开头的 pattern 自动加 `-e`、`--max-columns 500` 防长行刷屏。文件或目录不存在时返回 Claude Code 风格纠错（cwd 提示 + `Did you mean ...?` 相似文件/路径建议）；Glob 由 ripgrep 驱动，支持 `**/*.{js,ts}` 花括号展开和绝对路径 pattern，默认 newest-first |
| `Edit(file_path, old_string, new_string, replace_all?)` / `Write(file_path, content)` / `NotebookEdit(notebook_path, cell_id, new_source)` | 绝对路径编辑、完整写入和 Jupyter cell 修改；统一进入 transaction/rewind |
| `edit_file(file_path, old_string, new_string, replace_all=false)` | 基于完整读取凭证做精确文本替换（模型面已由 `Edit` 取代，仅历史重放保留，不对模型暴露） |
| `write_file(file_path, content)` | 创建文件，或基于完整读取凭证覆盖已有文件（模型面已由 `Write` 取代，仅历史重放保留，不对模型暴露） |
| `apply_patch` | 原子化的多文件 patch（模型可见） |
| `Bash(command, timeout?, description?, run_in_background?)` | 在 macOS Seatbelt 中执行 Bash 兼容命令；默认 timeout 为 120000 ms，前台超时后转后台，workspace 变化生成 transaction |
| `ShellJobRead(job_id, offset?, limit?)` / `ShellJobStop(job_id)` | 增量读取后台命令状态与完整输出，或终止整个进程组 |
| `web_search` / `web_fetch` | 公网搜索与只读抓取；当前资料、官方文档和竞品调研优先走这条通道 |
| `Agent` / `SendMessage` / `TaskStop` / `TeamMessage` | 派发子代理、与后台子代理通信、按 id 终止后台子代理、向启用的 Team teammate 发严格校验 mailbox 消息；`apply_agent_candidate` 是 sandbox 审阅流程内部调用的工具，不会出现在模型可见的工具列表里 |
| `mcp_list_servers` / `mcp_list_tools` / `mcp_call_tool` | 发现与调用 MCP 工具；仅在至少配置了一个 MCP server 时对模型可见 |
| `AskUserQuestion(questions)` | 向用户提 1-4 个多选问题（每问 2-4 个选项，支持 multiSelect 与 label/description/preview），对齐 Claude Code 的 `questions` 数组参数面 |
| `EnterPlanMode` / `ExitPlanMode` | 进入/退出 Plan 模式 |
| `TaskCreate` / `TaskGet` / `TaskUpdate` / `TaskList` | 结构化任务列表的增删查改；支持依赖、owner、metadata merge 和删除引用清理 |
| `read_tool_result` / `read_artifact` | 读取历史工具结果或内容寻址的 artifact |

---

## 权限模型

权限判定全部集中在 `agentlab/security/permissions.py`，不会散落在各个工具实现里。用户可见的模式只有四种：

| 模式 | 行为 |
|---|---|
| `default` | 普通本地读取和沙箱内 workspace 写直接执行（对齐 Codex workspace-write）；网络、外部写、危险操作由用户审批 |
| `acceptEdits` | 与 `default` 相同；越界请求由用户审批 |
| `plan` | 只读探索、只读 Shell 和当前 Plan 文件写入直接执行；其他副作用直接阻止 |
| `auto` | 与 `acceptEdits` 使用相同 sandbox；只有越界且可审的请求才交给独立 Auto reviewer |

新会话默认使用 `auto`：常规开发操作在沙箱中直接执行，需要审批的动作交给独立模型替用户审核。用户级/可信项目的 `permissions.defaultMode` 可以覆盖默认值，显式 `--permission-mode` 优先；禁用 auto 的配置仍会令启动回退到 `default`。

审核器看到保留的用户请求、近期工具证据、完整调用和沙箱限制。可完整解析但不在静态分类表中的命令（例如 Maven 构建、简单脚本）也可送审，不能仅因“未知命令”就必然弹窗。版本探测直接按只读处理；语法错误、解析失败、超过 50 个子命令或命令超过审核展示上限仍保守阻止或转人工。审核批准只授权当前调用，且不解除沙箱；高风险、外部写入、破坏性 Git/MCP、显式 `ask` 和审核器故障仍可能需要人工。业务选项的 `AskUserQuestion` 与安全审批是两种独立交互，auto 只在真正阻塞执行时询问业务选择。

`Shift+Tab` 固定在 `default → acceptEdits → plan → auto` 之间循环。离开 plan 会把未批准草稿记为 `suspended`，保留文件但停止注入“Plan mode is active”；重新进入 plan 可继续该草稿。多题问答的数字始终从业务选项开始，Enter 确认当前选项并进入下一题，自定义答案逐题保留，最后一题完成后才返回 agent。

非交互运行可使用审批策略 `never`：sandbox 内动作照常执行，需要升级的操作直接拒绝，不弹 UI。旧 `dontAsk` 配置会在加载时归一化为 `acceptEdits + never` 并给出迁移诊断。

Java/Maven 会自动使用受审核的域名代理和隔离 home；跨命令复用依赖时把 Maven 仓库显式放在工作区，例如 `.cache/maven`。源码回滚快照排除依赖缓存及有构建配置对应的 `target/build/dist`，避免打出大型 JAR 后每次启动都因快照预算而弹窗；普通大文件仍需完整回滚授权。开发服务须绑定回环地址。Shell 访问 `http://127.0.0.1:<port>` 需要审核该调用，批准后只开放对应本地端口；公共 `web_fetch` 的私网限制保持原有规则。

`--dangerously-skip-permissions` 不属于模式。它是显式危险启动参数，会在二次确认后关闭审批和 Shell sandbox，仅对本次 session 生效；managed settings 可以禁用它。它不应作为日常开发流程的一部分。

权限规则支持从以下位置加载并合并（不读取 `.claude` 目录，这是 AgentLab 自己的配置体系）：

```text
~/.agentlab/settings.json                 # 用户级
<workspace>/.agentlab/settings.json       # 项目级
<workspace>/.agentlab/settings.local.json # 项目本地（不建议提交）
managed-settings.json                     # 组织托管配置
```

用户级和 managed 设置可以完整生效。项目级与本地 settings 默认不可信：未 trust 时只能添加 `deny`/`ask`、切到 `plan`、关闭 auto 或危险 bypass、增加 filesystem deny 或 `sandbox.network.deniedDomains`；`allow`、Auto reviewer、filesystem allow 和联网放行等扩大权限的字段会被忽略并显示在 `/permissions`。普通本地读取本来就是广泛开放的，`additionalDirectories` 仅作为 legacy 字段读取并提示迁移，不再扩大 Shell cwd 或写入能力。即使项目已被信任，`sandbox.network.allowedPorts`、`shell.trustedBootstrap` 和 `web.fetch.allowedDomains` 仍只能由用户级或 managed 设置开启；项目与 local 只可通过 `web.fetch.deniedDomains` 收紧抓取。TUI 只会信任“当前工作区 + Git 身份 + 两份 settings 摘要”的组合；settings 或 Git 身份变化后自动失效。CLI/headless 保持受限，不会替项目文件写入信任记录。

Bash 权限顺序固定为：硬安全边界/managed deny → 控制路径（`.agentlab`/`.mcp.json`/`.git` 内部）和危险命令（`rm -rf /`、`curl|sh`）→ `deny`/显式 `ask` → `allow`/本次授权/已批准域名 → mode 的 sandbox 内默认策略 → 人工或 Auto reviewer。凭据文件（`.env`、`~/.ssh` 等）读开放，泄密靠网络闸 + prompt 纪律。复合命令逐个子命令匹配，安全 wrapper 和环境变量前缀会按规则类型剥离；语法错误、解析失败或超过 50 个子命令不能由模型审核放行。Tree-sitter 不可用时，受限 legacy tokenizer 仍会处理无替换、无 heredoc 的平面常见命令及 `&&`/`||`/管道，所以搜索、测试和 `cd <workspace> && git status` 不会因为解析器短暂不可用而额外审批；超出该子集仍按 `unknown` 进入 review。`rm -rf /`、删除 home、远程脚本 pipe shell、直接写 `.git/*` 等 circuit breaker 不能被规则或 Auto reviewer 放行。`/doctor` 会报告主 parser 或 legacy 降级状态；不会自动安装依赖。

模型和子代理的 `Bash` 在 macOS 以外、或 `sandbox-exec` 不可用时一律 fail closed。Seatbelt backend 从声明式 `EffectiveSandboxPolicy` 编译 profile：当前默认广泛允许本地读取，包括凭据文件；AgentLab 控制目录的内容读取和写入仍受保护，也可以配置 `sandbox.filesystem.denyRead` 额外拒绝指定路径。凭据读开放不等于没有泄露风险，提示词纪律与网络闸不能视为完整的数据防泄漏保证。写入仍限 workspace、runtime 与用户精确授权的根；外部写入只能由用户批准精确文件或目录，Auto reviewer 无权授权。Shell 子进程不能直接连接外网，只能连接 AgentLab 的 loopback HTTP/HTTPS CONNECT 代理，并且只读取 `sandbox.network` 的显式规则；IP 字面量、localhost、私网/链路本地/非公网 DNS 结果均被拒绝，默认只允许 80/443，额外端口必须在用户级或 managed `sandbox.network.allowedPorts` 中显式列出。`deny` 始终优先。后台 job 遇到未预批准的动态 hostname 会直接拒绝，不在后台弹审批。

`web_fetch` 是另一条只读公网通道，绝不把它的信任写入 Bash sandbox。每次请求先校验 HTTP(S)、URL 凭据、端口、DNS pinning 和公网地址；随后按 `deny（web.fetch 与 sandbox.network）→ web.fetch.allowedDomains → 兼容的 sandbox.network.allowedDomains → 本次/会话 Web 授权 → 内置官方开发文档清单 → 本轮 web_search 来源 capability → 审批` 决策。内置清单仅允许 AgentLab 的无认证 GET，不授权 Shell、MCP 写操作、上传或认证态访问。`web_search` 成功后只会给本 run 内、完全相同的 canonical URL 发放抓取 capability；它不跨 session、不放大为同域任意路径。抓取同 hostname 重定向会继续做 DNS/SSRF 检查，跨 hostname 则返回 `redirect_requires_approval`，必须把目标 URL 作为新请求重新判定。

`web_fetch` 对成功页面保留 15 分钟、50 MiB 上限的进程内 LRU 缓存；权限和安全检查仍在读缓存之前执行，缓存不持久化。失败会稳定标记为策略阻止、重定向待批准、超时、DNS/TLS、404、限流、反爬、登录、过大、非文本或正文为空等类型，并在 TUI 显示 host、provider、来源数、耗时与可行动的下一步。如果本轮某个 Web 失败没有被同一来源的成功请求恢复，最终回答会确定性披露未验证的来源和失败类别。

Auto reviewer 是一次独立 provider 调用，不复用主 Agent 推理；它只接收 `review_required` 的越界请求，并返回 `allow | deny | escalate`、风险等级、原因和仅当前调用有效的 `once` grant。宿主程序会把高风险、凭据、workspace 外写入、关闭 sandbox、破坏性 Git/MCP、发布或删除外部数据强制转人工或拒绝。超时、无效 JSON 和 provider 不可用时不执行：交互模式转人工，非交互模式拒绝。连续三次同类拒绝后停止自动重试并提示替代方案。

`safeSnapshot` 默认只持久化白名单环境变量，绝不保存或回放登录 shell 的 alias、function 与 `setopt`。只有用户级或 managed 明确设置 `shell.trustedBootstrap: true` 才会捕获并回放这类 bootstrap；`minimal` 仍可用。每次运行和后台 job 都会记录 backend 状态、有效网络策略与违规摘要。命令 exit 0 时，stderr 中的 Seatbelt 噪声仅作为 `partial` 诊断保留，不会伪装成失败；只有非零退出且有明确 Seatbelt 证据才是 `sandbox_blocked`。此时可按 `sandbox.allowUnsandboxedFallback` 最多重试一次：网络先扩展本次 sandbox 域名授权，关闭 sandbox 的回退只允许已证明只读、无网络、无敏感路径的本地命令；Auto reviewer 以外的风险均转人工或拒绝。`shell.interactiveStallMs`（默认 20000）会终止无输出且等待交互输入的后台任务，并标记为 `awaiting_input`。

`dangerouslyDisableSandbox` 已从模型可见的 Bash 参数中移除；遗留调用会明确拒绝，不能通过工具参数关闭边界。`!command` 复用同一 Bash runtime 并标记为 `user_direct`：Seatbelt 可用时，用户输入命令本身就是一次性授权，即使 AST 暂时无法分类，也不会再弹重复确认。硬拒绝、用户显式 `deny` / `ask` 规则、未授权网络 hostname、无 sandbox 和无法完整 rewind 的命令仍保留原有阻断或人工确认；这条直接命令规则也不会放宽模型或子代理 Bash 的权限。

---

## Skills：自定义斜杠工作流

Skills 是 AgentLab 自有的、用一份 Markdown 文件定义的斜杠命令工作流（**不兼容 Claude Code 的 `.claude` Skills**，路径和 frontmatter 格式都不同）。

放置位置：

```text
~/.agentlab/skills/<name>/SKILL.md              # 用户级
<workspace>/.agentlab/skills/<name>/SKILL.md    # 项目级（同名时覆盖用户级）
```

`SKILL.md` 需要一个 YAML frontmatter：

```markdown
---
description: 一句话描述这个 Skill 是做什么的
argument-hint: <可选，参数提示文案>
allowed-tools: [Read, Glob, Grep]   # 可选，收窄本次调用可用的工具
user-invocable: true                       # 可选，false 则不注册为斜杠命令
---

在这里写实际下发给模型的 prompt 正文，支持 `$ARGUMENTS`、`$1`…`$9` 占位符。
```

嵌套目录会被拼成带 `:` 的命令名，例如 `.agentlab/skills/review/security/SKILL.md` 会注册为 `/review:security`。`allowed-tools` 只能收窄工具可见范围，不能用来绕过权限模式或路径守卫。

---

## Plan / Task / Goal / Teams

- **Plan Mode**：进入后代理只能只读探索，并把方案写入一个专属的 Plan 文件。用户批准后 Plan 封存为验收契约，退出 Plan Mode 后主 Agent 再根据方案显式创建 Task；Plan 不会自动生成任务或派发 worker。
- **Task List**：把长任务拆成带依赖、负责人和状态的执行账本。任务调度器会在当前会话中寻找没有未完成依赖的任务，领取后自动派发；任务失败会按次数和间隔有限重试，租约过期后可以重新领取。Task completed 仍需要主 Agent 根据 handoff、diff 和测试证据确认，不等于 Goal achieved。
- **Goal**：通过 `/goal <CONDITION>` 设置跨多轮对话的完成条件。普通 turn 结束或后台任务完成后，由无工具评估器判断 `met`、`not_yet` 或 `impossible`；`not_yet` 才会触发续跑。`GoalSupervisor` 已提供检查接口，但定时后台 check-in 还没有完全接入运行循环。
- **Subagent / Team**：主 Agent 可以显式派发前台或后台 Subagent，并通过共享 Task、负责人、消息和 AgentRunRecord 协作。设置 `AGENTLAB_ENABLE_TEAMS=1` 后，`TeamMessage` 才会启用 mailbox；当前不实现全局 `--tasks`、定时任务、跨会话调度、nested teams、跨进程 worker 或自动合并 worker 修改。

自定义 Subagent 使用 Claude Code 风格 YAML frontmatter，例如放在项目 `.claude/agents/reviewer.md`：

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

Subagent 的生命周期记录包含 `run_generation`、`context_mode`、模型/权限快照、待处理消息和 worktree 引用；API 同时提供 Claude 风格的 `working`、`needs_input`、`stopped` 标签与旧 transcript 的 `running`、`waiting_permission`、`cancelled` 兼容值。Team mailbox 消息会在 lead 和 teammate 的下一次模型上下文构建前分别注入，并明确标记为不可信协调数据。

子代理上下文标注自身身份，协作状态列表只列出其他 worker，避免把自己的 transcript 当成外部证据。需要补查另一代理的完整记录时，用 `read_artifact` 读取精确 transcript 引用；`read_tool_result` 只读取工具输出 artifact。

状态层设计的教材式总览见 [`notes/06-Subagent与协作/06-Tasks-Plan-Goal-Teams状态层设计.md`](notes/06-Subagent与协作/06-Tasks-Plan-Goal-Teams状态层设计.md)。Task、Plan、Goal、长任务调度、运行账本、并行协作和 TUI 恢复的专题说明分别见 `notes/01-核心机制/03-Plan-Mode-设计.md`、`notes/01-核心机制/02-目标驱动运行控制.md`、`notes/06-Subagent与协作/05-Task-List-与验收机制设计.md`、`notes/06-Subagent与协作/11-长任务自动调度闭环.md`、`notes/01-核心机制/08-运行账本、预算策略与长任务-v11.md`、`notes/06-Subagent与协作/02-显式并行-Subagents-设计.md` 和 `notes/06-Subagent与协作/07-In-process子代理面板与会话切换设计.md`。

主代理不再使用 Git worktree 作为编辑前提。非 Git、没有 `HEAD`、目标文件带未提交改动都可以正常编辑；安全性由读取凭证、CAS 和 transaction 保证。Git worktree 只保留给后台 coding subagent 生成候选改动，位置在用户 session 数据目录而非项目 `.agentlab/`。候选采纳时会重验启动基线，再通过主文件事务做原子提交、字节/mode 保留和失败回滚。

---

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
- 每条 Agent 用户消息都会创建 checkpoint；文件首次在该轮被修改前，before-state 会进入内容寻址 ArtifactStore，回合结束时冻结 end manifest。`/rewind` 仿照 Claude Code：候选页显示最近六条历史消息和虚拟的 `(current)`，并展示该回合最终净 diff；有代码差异时提供 `Restore code and conversation`、`Restore conversation`、`Restore code`，无差异时只保留会话恢复，不显示灰色代码项。真正恢复代码才校验 workspace 外部漂移。恢复会话会回到该消息发送前，把原始输入放回 Composer 供编辑或重发，不自动执行，也不留下 rewind 状态行；代码恢复不改变 Composer。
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

---

## MCP 支持

AgentLab 内置 MCP（Model Context Protocol）客户端，可以配置任意 MCP Server：

- `/mcp` 查看已连接的 Server 与工具，`/mcp refresh` 重新连接，`/mcp tools` 列出可用工具。
- 接入后的工具会以 `mcp__<server>__<tool>` 的形式动态出现在工具列表中，和内置工具走同一套权限判定。
- 也可以通过 `mcp_list_servers` / `mcp_list_tools` / `mcp_call_tool` 让代理自行发现和调用。
- MCP 只在 `~/.agentlab/mcp.json` 与 workspace 根目录 `.mcp.json` 加载；项目内 `.agentlab/mcp.json` 不再参与运行时配置。

---

## Legacy 工作区状态清理

当前 session transcript 存放在用户目录 `~/.agentlab/`，不是 workspace `.agentlab/sessions/`。旧项目目录不会在启动时自动删除；需要清理时先执行 dry-run：

```bash
agentlab cleanup-legacy --cwd /path/to/workspace
```

确认输出后，使用显式删除；省略 `--yes` 时 CLI 会再次确认：

```bash
agentlab cleanup-legacy --cwd /path/to/workspace --delete
agentlab cleanup-legacy --cwd /path/to/workspace --migrate-mcp --delete --yes
```

该命令只会删除 `.agentlab/sessions/`、`.agentlab/checkpoints/`、`.agentlab/apply_transactions/` 和 `.agentlab/.DS_Store`，且拒绝 symlink。它保留 `settings*.json`、`skills/`、`evals/`。`--migrate-mcp` 只会在安全时把旧 `.agentlab/mcp.json` 移到根目录 `.mcp.json`：目标不存在时迁移，内容等价时仅删旧文件；目标冲突或旧 JSON 无效时不做改动。

---

## 项目结构

建议先读一次请求的主线，再按需进入工具、权限和会话实现。这里有三个生命周期不同的对象。

| 对象 | 管什么 | 从哪里读起 |
| --- | --- | --- |
| `AgentLabRuntime` | 一个工作区、一个活动会话。接收输入、协调调度、切换会话、关闭资源 | [runtime/engine.py](agentlab/runtime/engine.py) |
| `CodingAgent` | 持有执行依赖。每次 `run()` 进入主循环，直到回答、暂停、取消或异常 | [core/agent.py](agentlab/core/agent.py) → [core/loop.py](agentlab/core/loop.py) |
| `SessionRuntime` | 为一个会话组合存储，提供消息、计划、任务、变更和恢复视图 | [session/session.py](agentlab/session/session.py) → [storage/transcript.py](agentlab/storage/transcript.py) |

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
  mcp/  web/              # MCP 客户端和网络检索
  evals/                  # 确定性评测、SWE-bench 和历史评测
tests/                    # 含独立的 runtime/、tui/ 和架构约束测试
notes/                    # 本地中文设计笔记，默认不纳入 Git
```

### 一条输入怎样变成回复

1. TUI 展开文件提及，提交 `PromptSubmission`。[调度代码](agentlab/runtime/dispatch.py) 依次取出输入，后台子代理结束通知按 ID 合并。会话任务也要取得同一把执行锁。
2. 运行时创建本轮账本。`CodingAgent.run()` 按需组装上下文，请求模型。模型给出工具调用时，[工具批次](agentlab/core/tool_batch.py) 协调准备、审批、执行和结果回填，具体操作交给 [ToolExecutor](agentlab/core/tool_executor.py)。
3. 收到最终文本后，主循环按停止策略结束或继续。若活动目标还需检查，[Goal 逻辑](agentlab/runtime/goals.py) 沿用本轮预算。下一次独立输入会创建新账本。
4. 会话层保存可恢复的事实。TUI 通过 [事件适配](agentlab/tui/adapters.py) 和 [状态更新](agentlab/tui/events.py) 显示进度。流式增量和排队草稿不会各自成为可恢复消息。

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

当前运行时只管理一个活动会话，不提供跨工作区调度、常驻服务或远程通信。重构调整了 Python 内部导入路径，CLI 和会话 v11 格式保持不变。本地阅读可从 `notes/00-总览/01-架构总览.md` 和 `notes/01-核心机制/09-单会话运行时与调度设计.md` 开始。

---

## 配置

| 环境变量 | 说明 |
|---|---|
| `OPENAI_API_KEY` | OpenAI Platform API Key；交互式配置优先存入用户级凭据库 |
| `DEEPSEEK_API_KEY` | DeepSeek API Key；交互式配置优先存入用户级凭据库 |
| `AGENTLAB_CUSTOM_API_KEY` | 旧单 Custom 配置迁移或 CI 的 API Key fallback；新建命名连接通过 `/providers` 保存独立 key |
| `AGENTLAB_CUSTOM_BASE_URL` | 旧单 Custom 配置迁移或 CI 的 Base URL fallback；新建命名连接通过 `/providers` 保存独立 URL |

其余运行时行为（默认模型、上下文窗口、权限规则、Shell Sandbox 策略等）通过 CLI 参数和 `.agentlab/settings.json` 配置，详见 `--help` 输出与[权限模型](#权限模型)一节。

Shell 相关配置示例：

```json
{
  "sandbox": {
    "enabled": true,
    "backend": "seatbelt",
    "filesystem": {
      "allowWrite": [],
      "denyWrite": [],
      "denyRead": [],
      "allowRead": []
    },
    "network": {
      "allowedDomains": [],
      "deniedDomains": [],
      "allowedPorts": [80, 443]
    }
  },
  "web": {
    "fetch": {
      "allowedDomains": ["docs.example.com"],
      "deniedDomains": ["private.example.com"]
    }
  },
  "permissions": {
    "defaultMode": "auto",
    "autoReview": { "model": "your-review-model" }
  },
  "shell": {
    "defaultTimeoutMs": 120000,
    "maxTimeoutMs": 600000,
    "maxOutputChars": 30000,
    "backgroundOnTimeout": true,
    "environment": "safeSnapshot",
    "trustedBootstrap": false
  }
}
```

---

## Runtime 确定性评测

这套评测只替换 `LLMProvider` 的模型响应，实际经过 `CodingAgent`、`SessionRuntime`、Context Builder、权限、真实 macOS Seatbelt、子代理与工具执行链路。验证 Runtime 的工程行为，不评估模型自主编码能力，与 legacy 小任务及 SWE-bench 分开计数。

```bash
# 48 个场景，各运行两轮；不调用真实模型，不产生模型费用
uv run python -m agentlab.evals.runtime_eval --repeat 2 --output evals/reports/runtime/latest
```

覆盖 12 个进程强制退出/显式恢复、10 个合成长会话 Compact、16 个允许/禁止边界、10 个调度/Worktree/工具/MCP 场景。每个 Trial 使用隔离 HOME、Session store 与临时 workspace；Shell 必须由真实 Seatbelt 执行，环境不支持时明确失败，不以 mock 或 skip 代替。

产出 JSON、CSV 和中文 Markdown 报告。恢复比较最终文件、Git diff、Task、Plan、Runtime、交接证据与 finish；不要求中断历史逐字一致，也不声称任意副作用 exactly-once。Compact 统计实际模型请求（包括工具 schema）的项目估算 token，固定摘要不证明真实模型的语义压缩质量。

运行说明与场景目录见 [Runtime 评测说明](evals/runtime/README.md)。本次实测与修复记录见 [2026-10-09 Runtime 报告](evals/reports/runtime/2026-10-09-deterministic/report.md)。教材式设计笔记见 [`notes/08-平台与扩展/06-Runtime确定性评测.md`](notes/08-平台与扩展/06-Runtime确定性评测.md)。

---

## Legacy 自建评测

自 2026-10-09 起，以下自建评测标记为 **legacy（历史实验）**，不再推荐作为当前能力评测入口，也不将其通过率用于项目能力或稳定性结论。

| 历史实现 | 范围 | 保留用途 |
|---|---|---|
| 自建场景 Harness | `evals/cases/` 的 9 个任务，`agentlab-eval list/run/report`，对应离线脚本场景 | 复盘执行链路、权限与评分器问题 |
| `live_eval` | 5 个标准库 Python 小任务，`agentlab-live-eval` | 复盘早期真实模型、Plan 和子代理链路 |

原因是题目规模和代表性有限，部分验收偏重结构标记或预设路径；离线响应包含解题步骤，真实模型少量单次作答也不足以支持稳定能力结论。保留代码、入口和历史结果，便于复现与查阅，不继续作为正式评测体系扩展。

常规 `pytest` 回归继续维护；`tests/test_evals.py`、`tests/test_offline_evals.py`、`tests/test_live_eval.py` 仍留在默认测试集中，作为保留代码的回归检查，不作为能力成绩。SWE-bench 及其自动化运行不属于本次 legacy 范围，入口与行为不变。

归档范围见 [评测状态说明](evals/README.md)。历史记录见 [离线实验报告](evals/reports/2026-10-09-offline.md)、[真实模型实验报告](evals/reports/2026-10-09-live-eval.md)；对应设计笔记保留为 legacy 参考。

---

## SWE-bench Lite 开发集评测

已接入官方 Lite **dev 开发集的 23 题**：在每题独立 Docker 环境中运行 AgentLab，导出补丁，再在全新容器中使用官方测试评分。固定数据 revision 和 `swebench==4.1.0`；这是开发集评测，不是 Lite 300 题测试集成绩。

正式模型使用 DeepSeek-V4.1-Flash（`deepseek-flash`）。解题容器以非 root 用户运行，使用 `container` 沙箱后端和正常 `accept_edits` 权限，开放 Plan、任务追踪、Subagent/Worktree 并启用 Verification。Docker 内部网络阻止公网访问，独立转发器只接受固定模型的推理请求；评分数据与 Docker socket 不挂入解题容器。日常 macOS 默认沙箱仍为 Seatbelt。

需要可用的 Docker 和 Buildx。默认串行运行 x86_64 镜像，ARM Mac 使用模拟，首次下载和构建会比较慢；完整镜像需要额外的磁盘空间。空间紧张时按题串行准备，避免多个 Runtime 版本的任务镜像和并行预热挤满磁盘；可回收已结束且无容器引用的本次任务叠加镜像和构建缓存，保留冻结 Runtime、目标依赖基线与所有评测记录。

```bash
# 安装评测依赖、检查 Docker、下载固定版本的 23 题；均不调用模型
uv sync --extra dev --extra swebench
uv run --extra swebench agentlab-eval swebench doctor
uv run --extra swebench agentlab-eval swebench prepare

# 先验证一题的 Docker、工具和目标 Python；不调用模型
uv run --extra swebench agentlab-eval swebench prepare --images --check \
  --instance-id marshmallow-code__marshmallow-1359

# 空间充足后提前准备全部题目的镜像；不调用模型
uv run --extra swebench agentlab-eval swebench prepare --images --check

# 配好 DeepSeek 凭据后，在你选定的低价时段一键启动全部 23 题
uv run --extra swebench agentlab-eval swebench run
```

默认模型为 `deepseek-flash`，推理强度为 `high`。读取 `/providers` 已保存的凭据或 `DEEPSEEK_API_KEY`，不会把 key 写入运行配置。每题默认限制 60 次主模型调用、200 次工具步骤、累计 100 万总 token、6 万输出 token，Agent 超时 20 分钟、官方测试超时 30 分钟。累计 token 预算在请求返回后检查，可能超过一个请求的用量，**不能当作严格费用封顶**。完整串行运行也可能跨过低价时段；程序不会自动等待、定时启动或调整供应商价格。

```bash
# 先跑一题真实模型评测；这条命令会产生模型费用
uv run --extra swebench agentlab-eval swebench run --limit 1

# 继续同一场运行，已完成作答不重复调用模型
uv run --extra swebench agentlab-eval swebench resume <RUN_ID>

# 只重跑已有补丁的评分；不调用模型
uv run --extra swebench agentlab-eval swebench grade <RUN_ID>

# 查看最新报告；不需要 Docker 和 API key
uv run --extra swebench agentlab-eval swebench report
```

如果某题上次作答中断或报错，默认恢复会保留已有补丁和记录；需要再次调用模型时显式使用 `resume <RUN_ID> --retry-errors`。已经通过的题目不会重做，未通过官方测试的正常作答也不会自动重做。

结果保存在 `.agentlab/evals/swebench/runs/<RUN_ID>/`：`report.md`、`report.json`、`results.json`、`results.csv`、标准格式 `predictions.jsonl`，以及每题的补丁、transcript、用量、耗时和评分日志。失败、超时、空补丁都保留在分母中。可在 `run` 上提供 `--input-price`、`--cache-price`、`--output-price`，单位为所选 `--currency`（默认 USD，可选 CNY）/百万 token；输入和输出单价必须一起提供。未填单价时只记录用量，不假装知道账单；断线可能产生已计费但未返回用量的请求。

需要控制真实费用时，同时提供 `--max-cost`（每题每次）和 `--max-run-cost`（整场含重试），并填写 `--price-source`。封顶模式在每个请求前保守预留费用，`--request-max-output-tokens` 默认 8192；SDK 自动重试和流式失败补调关闭。用量未知仍不记零：有可信保守费用上界且额度充足时，可继续其他未执行题目；缺少上界则停止，失败题不自动重做。预算耗尽仍会评分已有补丁；新建 run 不代表用户总预算重新获得一份额度。

独立模型转发器只在发送任何 HTTP 请求之前有限重试临时 DNS 解析错误，已发送请求不补调。转发器单独冻结源码和镜像，便于修复传输故障而保留既有作答 Runtime；每次记录其镜像 ID，最终轮同时冻结两者。

初次全量运行可加 `--max-new-attempts 1 --stop-on-failure`，每次只新增一道作答，检查结果后再 resume；环境、评分或作答失败时先排查。作答容器只保留当前 Git checkout 的深度一快照，后续提交、标签和远端历史不对模型开放，避免从镜像中的未来修复获取答案。

容器只挂载该题的精简请求和独立输出目录；参考答案与隐藏测试仅在宿主评分端保存。评测保留正式文件、Shell、Plan、任务追踪、Subagent/Worktree 工具，关闭 Web、MCP 和询问用户，启用 Verification。宿主按预先授权的本地范围处理 Plan 和候选应用审批。解题容器没有公网出口，只能通过独立转发器访问固定模型推理接口。Agent 是否实际使用计划、压缩和子代理，由其自主决定，行为数据会记录。

本地重建需要可编辑安装的历史 Python 项目时，适配器使用独立兼容镜像标签，并在目标环境中固定 `pip<25`，避免新版 pip 移除旧安装接口导致构建失败；不修改项目代码或官方测试。已缓存的官方镜像仍优先复用，逐题镜像元数据会说明是否使用了兼容路径。

历史镜像的浮动依赖也可能使测试无法启动。适配器检查已有 Python 依赖：NumPy 2.x 约束为 `numpy<2`，pytest 8.x 约束为 `pytest<8`（保留旧测试初始化协议）；已装 VTK 但缺少 OpenGL 动态库时补齐系统库。均使用独立兼容镜像，并保留 pip 约束，避免评分前重新安装项目时又升级。解题和评分使用相同的目标依赖基线，官方源码、测试脚本和判定规则不变；镜像元数据保留原始镜像 ID 与兼容策略。环境故障必须修复后重新运行或重新评分，不能当作代码修复失败；正常未通过的补丁不因此获得重试。

本次真实 DeepSeek-V4.1-Flash 开发集评测已取得全部23题有效判定：**16/23（69.6%）成功、7题失败、基础设施错误0题**。这是诊断轮修复基础设施后的汇总；按用户修正目标补齐后停止，未启动独立全量 Final Run，不能写成 Lite test 排行榜成绩。详见[评测报告](evals/reports/swebench-lite-dev-v41flash-completed-20261010/report.md)与[逐题结果](evals/reports/swebench-lite-dev-v41flash-completed-20261010/results.csv)。

完整设计和排障说明见 [`notes/08-平台与扩展/04-SWE-bench-Lite开发集评测.md`](notes/08-平台与扩展/04-SWE-bench-Lite开发集评测.md)。

---

## 开发与测试

```bash
uv sync --extra dev

# 按改动范围跑对应测试，比全量测试反馈更快
uv run pytest tests/test_agent.py -q
uv run pytest tests/test_tools.py -q
uv run pytest tests/test_permissions.py -q
uv run pytest tests/runtime tests/test_architecture.py -q
uv run pytest tests/tui -q

# 全量测试
uv run pytest -q

# CLI/TUI 相关改动后确认入口仍正常
uv run agentlab --help
```

测试基于 `pytest` + `pytest-asyncio`（`asyncio_mode = auto`），TUI 部分包含基于 SVG 的界面快照测试（`tests/tui/`、`tests/snapshots/`）。

欢迎提 Issue 和 PR。这个项目的代码风格偏向「模块边界清晰、职责单一」：新增能力优先扩展现有抽象（`core` / `providers` / `tools` / `tui` / `security` / `runtime`），而不是直接在 TUI 或 CLI 里堆业务逻辑。

---

## 许可证

MIT License，见 [`LICENSE`](./LICENSE)。

# 终端使用与命令

在项目根目录执行 `uv run agentlab`。首次使用见[模型配置](configuration.md)，工具说明见[单会话执行与工具](harness.md)。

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

## 斜杠命令

本节针对独立终端。浏览器里的会话切换、模型选择、权限和任务控制范围见[网页命令](chat.md#网页命令)。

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

## Skills：自定义斜杠工作流

Skills 是 AgentLab 自有的、用一份 Markdown 文件定义的斜杠命令工作流（使用独立路径和 frontmatter 格式）。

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

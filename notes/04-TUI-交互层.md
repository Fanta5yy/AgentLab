# TUI 交互层

TUI 位于 `agentlab/tui/`，使用 Textual 实现 fullscreen 终端界面。它的职责是承载 Claude Code 风格的交互体验：结构化 transcript、权限模式切换、slash command、工具链路展示、内联审批和状态栏。

## 组件结构

```text
tui/
  app.py      Textual App、widgets、快捷键、slash command、审批
  models.py   run/message/tool/status/command view model
```

核心 widget：

- `AgentLabApp`：应用主体，持有 session、registry、provider、agent 和命令注册表。
- `TranscriptView`：滚动 transcript 容器，管理 run block 和 auto-follow。
- `RunBlock`：一次用户请求及其 task/assistant/tool 活动。
- `ToolStepWidget`：可折叠、可更新的工具步骤。
- `ApprovalPrompt`：内联审批按钮和 `y/n/Esc` 确认。
- `PlanQuestionPrompt`：plan 模式下的澄清问题选项卡片。
- `PlanReviewPrompt`：plan 模式下的结构化计划审批卡片。
- `SlashMenu`：输入 `/` 时显示的可过滤命令列表。
- `CommandFlowPanel`：slash command 的二级交互面板，用来做 session、legacy checkpoint 选择和短输入。
- `StatusBar`：cwd、git branch、model、permission mode、busy/idle、session、active context token 用量和 usage 摘要。

## 模式感知主题

TUI 会把权限模式映射成一组轻量主题色，而不是只在状态栏里显示一段普通文字。这样做是为了让用户一眼知道现在处在什么风险等级：`default` 偏蓝，表示常规确认；`acceptEdits` 偏绿，表示编辑会更顺滑；`plan` 偏紫，强调只读调研和计划；`auto` 偏黄，提醒自动执行范围更大。

实现上没有引入复杂主题系统，而是在显示层维护一个 `ModeTheme` 映射。每次模式变化，`_refresh_status()` 会同时更新三处：

- `StatusBar` 中的彩色 mode badge 和简短提示。
- 顶部 session line 的模式说明。
- `Screen` 上的 `mode-*` CSS class，用来驱动 prompt 边框和状态栏底色。

这个设计的取舍是：先把“模式变化要明显”这件事做好，但不把主题配置提前复杂化。未来 `/theme` 真正实现时，可以把 `ModeTheme` 替换成配置读取，现有 widget 不需要改交互逻辑。

## 为什么保留占位字段

`RunViewModel`、`ToolStepViewModel`、`TaskItemViewModel`、`StatusLineViewModel` 和 `SlashCommandViewModel` 预留了 streaming、token/cost/context、hook/MCP/subagent、sandbox/undo 等字段。

这些底层能力当前还没有完全成熟，但 TUI 先固定展示位置和数据边界。这样后续补 streaming、MCP 或更精细的 undo 时，只需要填充已有字段，不需要重写 transcript 结构。

## 事件驱动渲染

Agent loop 通过 `emit(event_type, payload)` 向 TUI 发当前生命周期事件：

- `run_started`：创建 run block。
- `model_started`：显示模型调用开始。
- `assistant_delta`：streaming 占位，当前非 streaming provider 不渲染 delta。
- `assistant_message`：追加候选 assistant 文本，但不直接结束 run；真正完成以 `run_finished` 为准。
- `verification_started` / `verification_finished`：更新 verifier 调用计数。
- `verification_skipped`：普通 run 或 task guard 没有调用 verifier，但仍更新 stop gate 状态。
- `run_continued`：verification gate 或 verifier 要求继续时保持 run 运行中。
- `tool_requested`：创建 tool step，并附带 diff preview。
- `permission_requested`：显示内联审批控件。
- `tool_started`：标记运行中。
- `tool_progress`：工具进度占位。
- `tool_finished`：记录结果、耗时和最终状态。
- `context_compacted`：在 transcript 中显示可读的 compaction 块，并更新内部 context summary；状态栏仍显示当前 active context token 用量。
- `task_created` / `task_updated` / `task_listed`：更新 run block 中的后端任务列表。
- `sandbox_started`：提示本 run 已启动 worktree sandbox。
- `sandbox_diff_ready`：记录最终 changed files 和 unified diff；`default` 模式会生成一个 `sandbox_apply` 确认步骤。
- `sandbox_apply_requested`：等待用户确认最终 diff。
- `sandbox_applied` / `sandbox_discarded` / `sandbox_apply_failed`：展示 apply、丢弃或失败结果。
- `undo_applied`：展示 `/undo` 已撤销的 transaction。
- `plan_question_requested` / `plan_question_answered`：展示 plan 澄清问题，并把选择或自由输入回填给模型。
- `plan_proposed` / `plan_reviewed` / `plan_tool_result`：展示计划卡片，记录批准、继续规划或取消后的状态。
- `run_finished` / `run_paused` / `run_failed` / `run_cancelled`：收束 run 状态，其中 paused 表示进度已保存但还没完成。

这套事件也写入 session，供恢复 transcript 使用。如果 session 只有 `message` 事件，会降级为 message-only transcript。

## Transcript 行为

用户消息使用 `> text`，assistant 回复使用轻量文本块，不再用大 Panel 包裹。tool step 默认一行 summary，成功后折叠；审批、运行中、错误、拒绝和带 diff 的工具保持展开。

如果当前 run 有后端 Task Graph，`RunBlock` 会在用户消息下方显示完成数、`ready/blocked/failed` 计数、当前 `in_progress` 项和任务明细。TUI 不从 assistant markdown 里解析 checkbox，而是只渲染 `schema_version=2` 的 `task_event` 重放得到的结构化状态；legacy task_event 只作为历史记录，不参与新快照。

`TranscriptView` 默认 auto-follow 到底部。用户向上滚动会暂停 auto-follow，避免读历史时被新输出拉走；向下滚到底部或按 `Ctrl+End` 后恢复。

鼠标滚轮/触控板由 App 层全局捕获，不依赖事件目标是否在 transcript 内。因此鼠标停在 prompt、状态栏或 tool step 上也会滚动 transcript。

## 内联审批

需要确认的工具调用显示在对应 tool step 内，而不是弹出 modal。用户可以点击 Approve/Deny，也可以按：

- `y` 或 `Enter`：批准当前审批。
- `n` 或 `Esc`：拒绝当前审批。

审批底层是 `asyncio.Future[bool]`。agent loop 在 `approve` callback 中等待 future，TUI 通过按钮或快捷键设置结果。为了兼容终端输入行为，prompt 不会被禁用，单独输入 `y` 或 `n` 也会被解释为确认。

default 模式下，单个写工具可能有两次确认：

1. 工具执行前的权限确认，决定是否允许它在 sandbox 里运行。
2. run 收尾时的最终 diff 确认，决定是否把 sandbox 结果 apply 回主 workspace。

第二次确认使用一个合成的 `sandbox_apply` tool step 展示最终 diff。这样用户看到的不是某个工具的预估 diff，而是整个 run 结束后的真实最终改动。

## Plan Mode 卡片

plan 模式下，TUI 额外承担两类用户输入：

- `ask_user_question`：模型给出 2-4 个选项，TUI 展示按钮；用户也可以直接在 prompt 里输入自由文本。
- `propose_plan`：模型提交结构化计划，TUI 展示 `Approve manually`、`Approve acceptEdits`、`Approve auto`、`Keep planning`、`Cancel` 五个动作。

计划相关 UI 使用完整彩色边框，而不是普通系统消息。原因是计划卡片是一次执行前的“闸门”：用户需要快速分辨它不是 assistant 普通回复，而是一个会影响后续权限模式和是否执行代码的决策点。澄清问题偏蓝，结构化计划偏紫；批准、继续规划、取消后的摘要会保留一条左侧状态色，方便恢复 session 后仍能看出计划结果。

批准计划会切出 plan mode，并按按钮切到 `default`、`acceptEdits` 或 `auto`。`Keep planning` 或直接输入反馈会把文字作为工具结果回填给模型，继续留在 plan mode。`Cancel` 只取消当前计划，不执行代码。

## Slash Commands

命令由 `SlashCommandRegistry` 管理，每个命令都有名称、说明、参数提示和 implemented 标记。简单命令仍然直接执行 handler；需要继续选择或输入的命令会打开 `CommandFlowPanel`。这样 `/resume` 可以像历史会话入口一样搜索和选择旧 session，`/rename` 可以接收标题输入，legacy `/rewind` 可以列出 checkpoint，而不是要求用户先复制 id。

这个设计刻意没有引入一整套 modal 路由。原因是当前 MVP 的二级交互都很短：搜索列表、选中、确认、取消。把它放在 prompt 上方，用户仍然停留在同一个输入区域，测试和恢复逻辑也更简单。后续 `/mode`、`/model`、`/agents` 如果要菜单化，可以复用同一个 flow。

已实现命令：

- `/help`
- `/clear`
- `/mode`
- `/plan [prompt]`
- `/model`
- `/resume [SESSION_ID]`
- `/rename [title]`
- `/init`
- `/status`
- `/tasks`
- `/parallel research [task_id ...] [--max N] [--focus TEXT]`
- `/compact [focus]`
- `/compact list`
- `/compact show [latest|compaction_id]`
- `/undo [latest|transaction_id]`
- `/rewind [latest|checkpoint_id] [code|conversation|both]`，legacy checkpoint 命令
- `/agents`
- `/agents run <agent> <task>`
- `/mcp`
- `/mcp refresh [server]`
- `/mcp tools [server]`
- `/doctor`
- `/exit`

占位命令：

- `/memory`
- `/hooks`
- `/statusline`
- `/theme`
- `/config`

占位命令会显示在菜单里，但不会进入模型。这样能提前固定 TUI 信息架构。

## 状态栏 Context

状态栏里的 `ctx` 显示 active model window 的本地 token 估算，格式是：

```text
ctx 30k/200k (15%)
```

这里的分子来自 `ContextManager.window_status().active_tokens`，分母来自当前有效上下文窗口。它不是 provider billing 的 input/output tokens，也不是精确 tokenizer 结果；它的目标是告诉用户“当前窗口用了多少”，方便理解什么时候会触发自动压缩。compaction 的策略、before/after token 和摘要仍然通过 `/status`、`/compact list/show` 和 transcript 里的 compaction 块展示。

## 快捷输入

- `!cmd`：不进入模型，直接创建本地 run block，并复用 `run_shell` 工具和权限审批。
- `@path`：将最多 5 个文件内容注入用户 prompt，路径仍限制在 workspace 内。

## 测试重点

`tests/test_tui.py` 覆盖：

- app 启动和 prompt 提交。
- 权限模式快捷键切换。
- 内联审批批准/拒绝。
- diff preview 展示。
- `/clear`。
- `/compact`、`/compact list/show`、`/undo`、legacy `/rewind`、`/agents`、`/tasks`。
- `/plan`、计划提问、计划审批和 plan artifact 恢复。
- task event 渲染和 session 恢复。
- assistant 候选回答不提前完成 run、`run_paused` 状态、`verification_skipped` 事件和 `/status` 中的 verification mode / model calls / verifications。
- `!cmd` 权限流程。
- transcript auto-follow、键盘滚动和鼠标滚动。
- 消息紧凑布局和工具折叠策略。

# Subagent 与任务列表设计

AgentLab 的 subagent 和任务列表服务同一个目标：让复杂任务从“一段很长的模型上下文”变成“可追踪、可恢复、可解释的工作单元”。主 agent 仍然负责判断和综合，subagent 负责在隔离上下文里完成一块具体工作。

## 为什么需要 subagent

编码任务里最容易失控的是上下文污染。主 agent 为了修一个小问题，可能要读很多文件、搜索很多候选路径、跑一些验证命令。所有中间结果都塞进主上下文后，后续决策会变慢、变贵，也更容易被无关信息带偏。

Claude Code 风格 subagent 的核心价值就是把这些中间探索放到独立 context window：子 agent 自己读文件、调用工具、整理证据，最后只把摘要、文件引用、风险和未决问题交回主 agent。这样主 agent 更像 planner/coordinator，而不是把所有细节都背在同一个窗口里。

## 当前实现

`dispatch_subagent` 是主 agent 看见的委派入口。它会根据参数和当前权限模式选择 subagent profile：

- `explore`：只读代码调研，暴露 `read_file`、`list_dir`、`search_text`、`glob_files`、`task_update`、`task_list`。
- `plan`：plan mode 专用，只读调研加 `ask_user_question`、`propose_plan` 和 task 工具，不允许写 workspace。
- `general-purpose`：受控执行型 subagent，可使用默认文件、shell 和 task 工具，但写入、shell、敏感路径仍走主系统的 permission layer、审批和 worktree sandbox。

项目级自定义 agent 放在 `.agentlab/agents/*.md`。文件使用 Markdown frontmatter 描述 `name`、`description`、`tools`、`model`、`permission_mode`、`max_turns`、`max_tool_steps`，正文作为 system prompt。非法配置会被跳过，并在 `/agents` 中显示错误，不影响内置 agent。

`ContextManager` 每轮会把可用 subagent 以轻量 snapshot 注入主 agent 上下文：

```text
Available subagents:
Use dispatch_subagent with agent=<name> when a subtask should run in an isolated context.
- explore [builtin, plan]: ...
- general-purpose [builtin, default]: ...
```

这个 snapshot 只暴露名称、description、权限模式、来源类型和工具摘要，不注入自定义 agent 的完整 prompt。它的作用是让主 agent 知道有哪些 worker 可以选择；是否派发、派发给谁，仍由主 agent 根据当前任务判断。

## 运行流程

```text
主 agent 调用 dispatch_subagent
  -> 选择 subagent profile
  -> 创建独立 SessionStore 和 ContextManager
  -> 子 agent 在自己的 context window 里循环调用模型和工具
  -> 工具执行复用 ToolExecutor
  -> 写入和 shell 继续经过权限、审批、worktree sandbox
  -> 如果来自主 run，subagent 复用主 run sandbox，最终 diff 仍由主 run apply/deny
  -> 如果独立运行，subagent 在 acceptEdits/auto 下可自行 apply transaction
  -> 子 agent 返回 summary / files_read / files_modified / risks / open_questions
  -> 主 session 记录 subagent_started/subagent_finished/subagent_failed
```

中间工具结果只写入子 session。主 session 不保存子 agent 的完整搜索过程，只保存生命周期事件、最终结构化结果和必要的 task event。这样做是为了把“证据压缩后的交接内容”和“子上下文里的原始探索”分开。

## 任务列表关系

AgentLab 的任务列表由 `task_event` 记录驱动：

```text
task_create -> append task_event(status=pending)
task_update -> append task_event(status=in_progress/completed/cancelled)
task_list/get -> 从 SessionStore.latest_tasks() 读取快照
```

如果 `dispatch_subagent` 传入 `task_id`，subagent 会把对应任务标为 `in_progress`，owner 更新为 `subagent:<name>:<sub_run_id>`；成功结束后标为 `completed`。没有传 `task_id` 时，委派只返回结果，不强行猜测要更新哪一个任务。

这个取舍让主 agent 仍然掌握任务拆分和验收；subagent 只负责推进被明确委派的工作单元。`VerificationGate` 仍会读取同一份 task snapshot，防止还有 `pending` 或 `in_progress` 任务时过早结束。

## 边界和后续

当前版本复现的是 Claude Code Dynamic Workflow 之前的 subagent 核心机制：profile、隔离上下文、工具白名单、权限继承、summary 回传和前台可见化。

暂不做：

- 后台 subagent 调度和恢复。
- 嵌套 subagent。
- subagent memory/hooks。
- WorkflowSpec、PlanGraph 或 Dynamic Workflow 重编译。

这些能力更接近 OnCall 的重型编排层，后续可以在当前 profile/runner/任务状态之上继续演进，而不是把第一版 subagent 和 workflow engine 混在一起。

# Subagent 与任务列表设计

AgentLab 的 subagent 和任务列表服务同一个目标：让复杂任务从“一段很长的模型上下文”变成“可追踪、可恢复、可解释的工作单元”。主 agent 仍然负责判断和综合，subagent 负责在隔离上下文里完成一块具体工作。

## 为什么需要 subagent

编码任务里最容易失控的是上下文污染。主 agent 为了修一个小问题，可能要读很多文件、搜索很多候选路径、跑一些验证命令。所有中间结果都塞进主上下文后，后续决策会变慢、变贵，也更容易被无关信息带偏。

Claude Code 风格 subagent 的核心价值就是把这些中间探索放到独立 context window：子 agent 自己读文件、调用工具、整理证据，最后只把摘要、文件引用、风险和未决问题交回主 agent。这样主 agent 更像 planner/coordinator，而不是把所有细节都背在同一个窗口里。

## 当前实现

`dispatch_subagent` 是主 agent 看见的委派入口。它会根据参数和当前权限模式选择 subagent profile：

- `explore`：只读代码调研，暴露 `read_file`、`list_dir`、`search_text`、`glob_files`、`task_update`、`task_replan`、`task_list`、`task_next`。
- `plan`：plan mode 专用，只读调研加 `ask_user_question`、`propose_plan` 和 task 工具，不允许写 workspace。
- `general-purpose`：受控执行型 subagent，可使用默认文件、shell 和 task 工具，但写入、shell、敏感路径仍走主系统的 permission layer、审批和 worktree sandbox。

项目级自定义 agent 放在 `.agentlab/agents/*.md`。文件使用 Markdown frontmatter 描述 `name`、`description`、`tools`、`model`、`permission_mode`、`max_turns`、`max_tool_steps`，正文作为 system prompt。非法配置会被跳过，并在 `/agents` 中显示错误，不影响内置 agent。

`dispatch_parallel_subagents` 是另一条更重的入口。它不代表 Task Graph 默认会自动并行，也不会把所有 DAG 节点都派出去。只有用户当前消息明确要求“并行调研 / parallel research / parallel subagents”，或者在 TUI 里使用 `/parallel research`，主 agent 才可以调用这个工具。

第一版 parallel subagents 只做 `mode=research`：

- 只派发当前 `ready` task；`pending`、`blocked`、`in_progress`、`failed`、`completed` 都会跳过并记录 reason。
- 没传 `task_ids` 时，按创建顺序取最多 `max_parallel_subagents` 个 ready task，默认 3 个。
- 只允许 `explore` 或同等只读 plan 权限的自定义 agent。
- 工具白名单收窄为 `read_file`、`list_dir`、`search_text`、`glob_files`、`task_list`、`task_get`，不允许子 agent 在并行 research 里调用 `task_update`、`task_replan`、`task_next`、shell 或写工具。
- 子 agent 返回后只写 `type=subagent` evidence；open questions 会把父 task 标成 `blocked`，执行错误会标成 `failed`，但成功不会直接标成 `completed`。

这个取舍是刻意的：DAG 天然可以表达并行机会，但“可以并行”不等于“默认应该并行”。普通编码任务里，并发子 agent 会增加 token、状态竞争和结果汇总成本；只有用户明确想要多路探索时，额外复杂度才值得。

`ContextManager` 每轮会把可用 subagent 以轻量 snapshot 注入主 agent 上下文：

```text
Available subagents:
Use dispatch_subagent with agent=<name> when a subtask should run in an isolated context.
Use dispatch_parallel_subagents only when the user explicitly asks for parallel research/subagents; it dispatches ready tasks to read-only research subagents and leaves completion to the parent agent.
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

AgentLab 的任务列表现在是 Task Graph V2，由 `schema_version=2` 的 `task_event` 记录驱动：

```text
task_create -> append task_event(status=ready/pending)
task_next -> 读取当前 ready task
task_update -> append task_event(status=in_progress/completed/blocked/failed/cancelled)
task_replan -> 取消旧 task，创建 replacement task，并记录 supersedes/replan_reason
task_list/get -> 从 SessionStore.latest_tasks() 读取 v2 快照
```

每个 task 可以声明 `depends_on`、`acceptance_criteria`、`verify_commands` 和 `evidence`。无依赖任务默认 `ready`；依赖未完成时保持 `pending`。完成任务不能只靠模型一句“done”，必须带 evidence；如果配置了 `verify_commands`，系统会通过现有 `run_shell` 权限和审批链路执行，成功时写入 command evidence，失败时把 task 标为 `failed`。

如果 `dispatch_subagent` 传入 `task_id`，subagent 会把对应任务标为 `in_progress`，owner 更新为 `subagent:<name>:<sub_run_id>`；成功结束后只写入 `type=subagent` 的 evidence，不直接标为 `completed`。如果子 agent 返回 open questions，父 task 会变成 `blocked`；如果子 agent 失败，父 task 会变成 `failed`。这样主 agent 仍然掌握最终验收和重规划，而不是把“完成”外包给子上下文。

如果 `dispatch_parallel_subagents` 接管 task，owner 会写成 `parallel:<agent>:<dispatch_id>:<sub_run_id>`。这让 `/tasks` 和 session 事件里能看出任务是被某个并行批次处理过，而不是普通单 subagent。并行批次结束时会产生 `parallel_subagents_finished` runtime event，并带回每个 task 的 summary、files_read、risks、open_questions 和 skipped reason；主 agent 随后要逐项检查 evidence，再决定 `task_update(status=completed)` 或 `task_replan`。

`VerificationGate` 读取同一份 task graph。存在 `ready`、`in_progress` 或 `failed` task 时，gate 会让主模型继续推进；只有 blocked/pending 且没有可推进项时，才进入 verifier，让它决定是需要用户输入、阻塞暂停，还是给出重规划方向。

## 边界和后续

当前版本复现的是 Claude Code Dynamic Workflow 之前的 subagent 核心机制，并把 task list 升级为前台 Task Graph：profile、隔离上下文、工具白名单、权限继承、summary/evidence 回传和前台可见化。

暂不做：

- 后台 subagent 调度和恢复。
- 嵌套 subagent。
- 并行写入型 subagent。
- subagent memory/hooks。
- 后台 WorkflowSpec 或跨 run Dynamic Workflow 重编译。

这些能力更接近 OnCall 的重型编排层，后续可以在当前 profile/runner/任务状态之上继续演进，而不是把第一版 subagent 和 workflow engine 混在一起。

# 显式并行 Subagents 设计

Task Graph V2 让任务之间的依赖关系变清楚了：没有依赖的 ready task 理论上都可以并行推进。但 AgentLab 没有把 DAG 直接做成默认并行 executor，而是选择一条更像 Codex 的路线：默认仍由主 agent 顺序推进；只有用户明确说“并行调研 / parallel research / 开几个 subagent”，才启用 parallel subagents。

这个设计解决的是“多路探索”问题，不是“后台工作流引擎”问题。它适合让几个只读 subagent 同时查不同模块、梳理风险、定位测试入口，然后把证据交给主 agent；它不适合第一版就并行改文件，因为写入会带来冲突、权限、sandbox apply 和验收顺序问题。

## 触发条件

并行 subagents 是显式 opt-in：

- 用户可以在 TUI 输入 `/parallel research [task_id ...] [--max N] [--focus TEXT]`。
- 用户也可以在普通 prompt 里明确要求 parallel subagents、parallel research 或并行调研。
- 系统提示要求模型不要因为 Task Graph 里有多个 ready task 就自动调用并行工具。

`/parallel research` 本身不直接调业务代码。它只是启动一次普通 agent run，并把用户意图写清楚：请使用 `dispatch_parallel_subagents(mode=research)`，并在结果回来后由主 agent 汇总、验收、完成或重规划 task。这样 TUI 不承担调度逻辑，调度仍然留在 agent loop 和工具层。

## 工具语义

`dispatch_parallel_subagents` 是一个 read-only 工具，但它会更新后端 task state，因为 task event 属于 agent 执行账本，不是 workspace 文件副作用。

参数：

- `task_ids`：指定要派发的 task；为空时自动选择当前 ready task。
- `mode`：第一版只支持 `research`。
- `agent`：默认 `explore`，也可以用权限不高于 plan 的只读自定义 agent。
- `max_agents`：本次最多派发几个 subagent，还会被 `AgentRunConfig.max_parallel_subagents` 截断，默认 3。
- `focus`：给所有 subagent 的额外关注点。
- `max_turns` / `max_tool_steps`：可选覆盖子 agent 预算。

返回结果包括：

- `dispatch_id`：并行批次 id。
- `results`：每个子 agent 的 `task_id`、`sub_run_id`、`status`、`summary`、`files_read`、`risks`、`open_questions`。
- `skipped`：未派发的 task 和原因，例如 `not_found`、`status:blocked`、`max_agents_limit`。
- `no_ready_tasks`：没有任何可派发 task 时为 true。

## 调度和状态

工具只会派发 `ready` task。`pending` 说明依赖没完成，`blocked` 说明需要外部信息，`in_progress` 说明已经有人接管，`failed` 应该由主 agent 修复或 replan，`completed/cancelled` 已经关账；这些状态都不会被 parallel research 抢走。

派发时，每个 task 会先变成 `in_progress`，owner 写成：

```text
parallel:<agent>:<dispatch_id>:<sub_run_id>
```

这个 owner 不是权限机制，只是可观测性字段。它让 `/tasks`、session JSONL 和面试讲解里都能看出：这个 task 是被某个并行批次里的某个 subagent 处理过。

并行执行使用 `asyncio.gather` 加 semaphore 控制并发数。第一版不做后台 worker、不跨进程续跑、不做嵌套 subagent；所有派发、等待、结果汇总都发生在当前 agent run 内。

## 为什么只读

并行 research subagent 的工具白名单被刻意收窄：

```text
read_file
list_dir
search_text
glob_files
task_list
task_get
```

它不能调用 `task_update`、`task_replan`、`task_next`，也不能运行 shell 或写文件。原因很简单：多个子 agent 同时修改同一个 task graph，会产生状态竞争；多个子 agent 同时改 workspace，会引入冲突、审批和 apply 顺序问题。第一版把子 agent 定位为“证据采集者”，不是“完成裁判”。

子 agent 成功返回后只追加 `type=subagent` evidence，task 仍然保持 `in_progress`。如果子 agent 返回 open questions，父 task 变成 `blocked`；如果子 agent 执行失败，父 task 变成 `failed`。最终是否完成，必须由主 agent 检查 evidence 后调用 `task_update(status=completed, evidence=...)`，或根据结果调用 `task_replan`。

## TUI 和上下文

TUI 会展示两个层次：

- 每个子 agent 的 `subagent_started/subagent_finished/subagent_failed`。
- 整个批次的 `parallel_subagents_started/parallel_subagents_finished`。

run 卡片里只显示精简摘要，例如：

```text
parallel research 2/3 finished, 1 blocked
```

上下文注入也只保留精简 task graph、最近 evidence 和 open questions，不注入每个 subagent 的完整 transcript。完整探索过程留在子 session；主上下文只看到能帮助决策的压缩结果。

## 边界和后续

当前版本刻意不做：

- 自动把 DAG ready task 全部并行执行。
- 并行写入型 subagent。
- 后台 worker、跨 run 自动续跑或并行 apply。
- 子 agent 嵌套派发子 agent。

后续如果要支持写入型并行，可以在当前设计上继续加三层保护：每个写入 task 独立 sandbox、主 agent 做 diff 合并和冲突处理、每个 task 必须通过 verify commands 后才能 apply。那会更接近真正 workflow engine，不适合作为当前 MVP 的默认路径。

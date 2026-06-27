# Task Graph 与验收机制设计

AgentLab 早期的 task list 只是一个后端 checklist：模型创建任务、把某一项标为 `in_progress`，最后再自己标成 `completed`。这个版本能防止复杂任务做到一半就直接总结，但它有一个明显问题：**完成是模型自报的，不是系统可验收的**。

这次改造把 task list 升级成 Task Graph V2。目标不是一步到位做后台 workflow engine，而是在前台 agent run 内解决三件事：知道下一步该做什么、知道为什么卡住、知道凭什么说完成。

## 为什么需要 Task Graph

真实编码任务经常不是线性清单。比如先调研配置，再改 provider，再补测试，最后更新文档。后面的任务依赖前面的发现；中间如果发现计划错了，需要拆分或替换任务；完成后还要有测试或证据说明“确实做完了”。

Markdown checkbox 很难表达这些关系。它不能稳定恢复，不能被 TUI 和 agent loop 共同消费，也不能让停止条件做确定性判断。Task Graph V2 把这些状态写成 `task_event`，让模型、TUI、verification gate 和 session resume 看到同一份结构化事实。

## 核心字段

每个 v2 task 都带 `schema_version=2`。旧 session 里的 task_event 不迁移，`SessionStore.latest_tasks()` 会忽略它们，把旧任务归为 legacy 历史。这是一个有意取舍：项目还没投入日常生产，保持当前架构清楚比兼容旧 checklist 更重要。

状态包括：

- `pending`：依赖还没完成，暂时不能做。
- `ready`：依赖已满足，可以作为下一步。
- `in_progress`：当前正在做。
- `completed`：完成且有 evidence。
- `blocked`：无法继续，需要用户决策或重规划。
- `failed`：尝试过但验证失败或工具失败，需要修复或 replan。
- `cancelled`：被用户或 `task_replan` 取消，不再阻塞收尾。

任务关系字段包括 `parent_id`、`depends_on`、`blocks`、`plan_id` 和 `run_id`。第一版只做前台调度，不启动后台 worker；这些字段先服务当前 run 内的依赖判断、上下文快照和后续恢复。

验收字段包括 `acceptance_criteria`、`verify_commands` 和 `evidence`。`acceptance_criteria` 是人和模型读的完成条件；`verify_commands` 是系统可执行的检查；`evidence` 是完成、失败、subagent 交接时留下的证据。

## 为什么说它是轻量状态机

Task Graph V2 不是一组给模型看的 checkbox，而是一套轻量状态机。它有明确的状态集合，也有由工具和 gate 触发的状态迁移：

- `task_create` 根据依赖把任务放进 `ready` 或 `pending`。
- `task_next` 只返回当前可执行的 `ready` 任务。
- `task_update` 把任务推进到 `in_progress`、`completed`、`blocked` 或 `failed`，其中 `completed` 必须带 evidence 或 verify command。
- 依赖任务完成后，系统会把下游任务从 `pending` 解锁到 `ready`。
- verify command 失败时，任务从候选完成回到 `failed`，并留下 command evidence 和 next action。
- `task_replan` 会把旧任务标成 `cancelled`，再创建 replacement tasks，用 `supersedes` 和 `replan_reason` 保留重规划历史。
- `VerificationGate` 在模型想收尾时读取这些状态：有 `ready/in_progress/failed` 就继续执行，只有 `pending/blocked` 就进入 verifier 判断暂停或重规划，全部完成后才进入整体收口。

所以它可以被描述为“Task Graph 状态机驱动的长任务闭环”：主 agent 不是凭一句自然语言判断任务有没有做完，而是看结构化状态、依赖、证据和验证结果来决定继续、暂停、重规划还是最终回答。

但它还不是完整 workflow engine。当前没有后台 worker、跨 run 自动调度、持久化 WorkflowSpec 或独立 scheduler；状态迁移主要发生在前台 agent run 内，由主模型调用 task tools 推进。这个边界是有意保留的：MVP 阶段先把长任务闭环做清楚，后续如果要升级 Dynamic Workflow，可以在这套状态模型上继续扩展。

## 运行流程

创建任务时，`task_create` 可以创建单个任务，也可以创建一个小 DAG。没有依赖的任务进入 `ready`；带依赖的任务进入 `pending`。`task_next` 返回创建顺序里第一个 `ready` 任务，让模型不必每次自己从完整列表里猜下一步。

模型开始处理某个任务前，应该把它标为 `in_progress`。如果任务做完，不能裸调用 `task_update(status=completed)`；必须提供 evidence，或者让系统执行该任务的 `verify_commands`。验证命令通过现有 `run_shell` 权限链路执行，仍然受 plan/default/auto、审批和 sandbox 约束，不会绕过安全策略。

如果验证成功，系统追加 `type=command` 的 evidence 并允许任务完成。如果验证失败，任务进入 `failed`，记录 stdout/stderr 摘要和 `next_action`。这时 gate 会继续让主模型修复或 `task_replan`，而不是把失败任务当作已完成。

如果计划本身错了，模型调用 `task_replan`。它会取消旧任务，记录 `replan_reason` 和 `supersedes`，再创建 replacement tasks。这样历史不会被覆盖，面试时也能讲清楚 agent 是如何从错误计划里恢复的。

## 和停止判断的关系

`VerificationGate` 不再只看 `pending/in_progress`。它现在按状态分流：

- 有 `ready`、`in_progress` 或 `failed`：直接继续主模型，让它推进、补证据、修复或 replan。
- 只有 `pending/blocked` 且无 ready 项：进入 verifier，让它判断是需要用户输入、阻塞暂停，还是有可行的重规划方向。
- 全部 `completed/cancelled`：如果本 run 有 task 活动，候选最终回答进入 run-level verifier。

这让 task evidence 和 verify command 负责单项验收，`RunVerifier` 负责最后的整体验收。两者分工不同：前者是执行单元能不能关账，后者是用户目标整体是否满足。

## Subagent 的角色

Subagent 仍然是隔离上下文的 worker，不是最终验收者。`dispatch_subagent(task_id=...)` 会把父任务标为 `in_progress`，owner 改成 `subagent:<name>:<sub_run_id>`。

子 agent 成功返回时，只写入 `type=subagent` evidence，包括 summary、读过/改过的文件、风险和 open questions。它不会直接把父 task 标为 `completed`。如果有 open questions，父 task 变成 `blocked`；如果子 agent 失败，父 task 变成 `failed`。这样主 agent 仍然负责看证据、跑验证命令、决定完成或重规划。

## 测试边界

这次测试覆盖四类风险：

- 工具层：DAG 创建、`task_next`、裸完成拒绝、验证命令成功/失败、`task_replan`。
- Agent loop：未完成 ready task 阻止提前 final；完成后触发 verifier；blocked 且无 ready 项会暂停。
- Subagent：接管 task 后写 owner/in_progress；成功只追加 evidence，不直接 completed。
- Session/TUI/context：v2 task_event 能重放；legacy task_event 被忽略；TUI 显示 ready/blocked/failed 计数；context 只注入精简 task graph。

## 当前限制

第一版仍然是前台编排，不做后台 worker、跨 run 自动续跑、并行调度或完整 WorkflowSpec。`blocks` 和 `parent_id` 已进入数据模型，但当前主要依赖 `depends_on` 做 ready/pending 判断。后续如果要做 Dynamic Workflow，可以在这套 v2 task_event 上继续演进，而不是再从 markdown checklist 重新起步。

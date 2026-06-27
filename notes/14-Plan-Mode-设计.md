# Plan Mode 设计

AgentLab 最早的 `plan` 只是一个权限模式：模型只能看到只读工具，写文件和 shell 都被拒绝。这个版本能保证“不乱改代码”，但还不像 Claude Code 的 plan mode。真实使用里，计划不是一次性回答一段 markdown，而是一个协作过程：先调研，遇到不确定就问用户，方案成熟后再拿出一份可审批的计划。

Plan Mode V2 的目标就是补上这个闭环：**只读探索 -> 澄清问题 -> 结构化计划 -> 用户审批 -> 切换执行权限**。

## 核心概念

### PermissionMode.PLAN

`PermissionMode.PLAN` 仍然是权限模式，但语义从“只能读”扩展为“只能做计划相关的无工作区副作用动作”。

允许：

- 读文件、列目录、搜索、glob。
- 只读 `explore` / `plan` subagent；即使模型请求写入型 subagent，内部工具仍会被 plan 权限拦住。
- `task_*` 后端任务状态工具。
- `ask_user_question` 和 `propose_plan`。
- 白名单探索 shell，例如 `rg`、`git diff`、`pytest`。

拒绝：

- `write_file`、`edit_file`、`batch_replace` 等写文件工具。
- 危险 shell。
- 安装、格式化、迁移、提交、推送、删除、重定向和命令串联等可能修改工作区或环境的 shell。

### PlanArtifact

计划不再只是 assistant 的普通文本，而是 session 里的结构化 artifact：

```text
plan_id
run_id
prompt
title
markdown
status: proposed / approved / feedback / cancelled
decision: approve_default / approve_acceptEdits / approve_auto / continue_planning / cancel
feedback
created_at
updated_at
```

这样做的原因是：TUI 可以恢复计划卡片，`ContextManager` 可以把最近计划注入下一轮模型上下文，测试也不用从 markdown 里猜状态。

### Plan-only 工具

`ask_user_question` 和 `propose_plan` 是 plan-only 工具，只在 `ToolRegistry.schemas(PermissionMode.PLAN)` 中暴露。

`ask_user_question` 用来处理“不清楚的时候问用户”。模型必须给 2-4 个真实选项，TUI 可以展示按钮；用户也可以直接输入自由文本。

`propose_plan` 用来提交最终计划。它不会修改代码，只会把计划交给 TUI 审批。审批结果作为 tool result 回填给模型。

## 运行流程

典型流程如下：

```text
用户切到 plan 或输入 /plan prompt
  -> agent loop 用 plan 工具视图调模型
  -> 模型读取文件、搜索或运行白名单探索 shell
  -> 如果信息不足，调用 ask_user_question
  -> TUI 展示选项，用户选择或输入反馈
  -> 模型继续规划
  -> 模型调用 propose_plan
  -> TUI 展示计划审批卡片
```

计划审批卡片有五个动作：

- `Approve manually`：切到 `default`，后续写入仍逐个审批。
- `Approve acceptEdits`：切到 `acceptEdits`，后续普通文件编辑自动通过。
- `Approve auto`：切到 `auto`。
- `Keep planning`：保持 plan，把反馈回填给模型。
- `Cancel`：取消当前计划，不执行代码。

批准计划后，agent 在同一次 run 中切出 plan mode。也就是说，模型下一轮如果继续请求写文件，权限层会按新的执行模式判断。

## 上下文与恢复

Plan Mode V2 新增 `plan_event`。它和 `task_event` 类似，都是 append-only 事件，不覆盖历史：

- 提交计划时写入 `status=proposed`。
- 审批后写入 `approved`、`feedback` 或 `cancelled`。
- resume 时 TUI 根据最新 `plan_event` 恢复计划卡片。
- `ContextManager` 每轮注入最近 approved plan 和最新 plan snapshot。

这样可以避免一个常见问题：用户批准了计划，但下一轮模型只看到普通聊天历史，容易忘记具体方案。把 plan snapshot 单独注入后，计划变成运行时状态，而不是一段容易被压缩掉的文本。

## 和普通任务列表的区别

`task_*` 是执行过程中的进度账本，适合表达“正在做哪些步骤”。

Plan Mode 是审批前的方案协作，适合表达“到底要怎么做、为什么这样做、哪些边界不做”。

两者可以一起用：模型在 plan 阶段可以创建任务来管理调研过程，但最终是否进入执行，仍然由 `propose_plan` 的审批结果决定。

## 当前边界

第一版没有做这些 Claude Code 高级能力：

- 不支持 `Ctrl+G` 用外部编辑器改计划。
- 不支持批准计划时清空 planning context。
- 不支持 `opusplan` 这种计划阶段和执行阶段切换不同模型。
- 不支持云端 Ultraplan。

这些能力都建立在当前 artifact/审批闭环之上，后续可以逐步加。

## 测试重点

测试覆盖分四层：

- 权限层：plan 下写入、危险 shell、安装/重定向命令被拒绝，白名单探索 shell 可通过。
- 工具层：plan-only 工具只在 plan schema 中出现，并能等待 TUI/fake callback。
- agent loop：`ask_user_question` 结果能回填给模型；`propose_plan` 的继续规划、取消和批准都能写入 session；批准后能在同一次 run 切换权限并执行写入。
- TUI/session：计划卡片展示、按钮/自由输入反馈、`/plan` 命令和 resume 恢复 plan artifact。

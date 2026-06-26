# Subagent 与任务列表设计

AgentLab 的 subagent 和任务列表都服务同一个目标：让复杂任务变得可控、可恢复、可解释。它们不是单纯的 UI 装饰，而是 agent loop 的运行结构。

## 参考对象

Claude Code 的公开文档把 subagent 描述为独立上下文里的专职 worker：它有自己的 system prompt、工具限制和权限边界，适合把大量搜索、文件读取或专项分析隔离在主对话之外。Claude Code 也有内置 Explore 和 Plan subagent，其中 Explore/Plan 都是只读工具集，主要用于代码库调研和计划前置。

Claude Agent SDK 的 todo 设计也已经从单次重写 todo 数组，演进为 `TaskCreate`、`TaskUpdate`、`TaskList`、`TaskGet` 这样的结构化任务工具。这说明任务列表更像后端状态机，而不是 assistant 随手输出的一段 markdown。

Codex 当前会话环境里也能看到类似边界：计划状态通过专门工具更新，subagent 需要显式授权后才会 spawn。可见“任务进度”和“并行代理”都应进入运行时约束，而不是只交给前端展示。

## AgentLab 的 V1 取舍

第一版只实现 read-only Explore subagent，不做会写代码的 general-purpose subagent。

原因是写入型 subagent 会立刻带来更多边界问题：

- 多个 agent 同时写文件时如何审批和 checkpoint。
- 子 agent 的 shell 命令如何继承主会话权限。
- 子 agent 的改动如何和主 agent 当前上下文合并。
- 用户如何在 TUI 中理解子 agent 的中间状态和风险。

这些问题都值得做，但不适合和第一版任务状态一起混进 MVP。当前实现先把“独立上下文、只读工具集、摘要回传”打稳，已经能解释 Claude Code 风格 subagent 最核心的上下文隔离价值。

## 后端任务列表

AgentLab 的任务列表由 `task_event` 记录驱动：

```text
task_create -> append task_event(status=pending)
task_update -> append task_event(status=in_progress/completed/cancelled)
task_list/get -> 从 SessionStore.latest_tasks() 读取快照
```

这样设计有几个好处：

- TUI 恢复时可以重放任务状态。
- 模型下一轮能通过 `ContextManager` 注入的 task snapshot 继续推进。
- 测试可以直接断言 session 状态，而不是解析 assistant 文本。
- plan 模式也可以创建和更新任务，因为这些工具不修改 workspace 文件。

## subagent 的边界

`delegate_task` 仍然是主 agent 看见的工具名，避免破坏现有提示和测试。内部实现升级为 `ExploreSubagent`：

- 使用独立 `SessionStore` 和 `ContextManager`。
- 复用 parent provider、model 和 run config。
- 固定 `PermissionMode.PLAN` 的工具视图。
- 只注册 `read_file`、`list_dir`、`search_text`、`glob_files`、`task_update`、`task_list`。
- 中间工具结果留在子 session，最终只把摘要和文件引用返回主 agent。

如果没有 provider 或 model，例如单元测试直接调用 `delegate_task`，subagent 会回退到轻量 workspace 文件概览。这保证工具在无真实 API key 环境下仍可测试。

## 后续扩展

下一步可以考虑：

- 给 subagent 增加运行中状态面板和取消能力。
- 支持 project/user 级 subagent 定义文件。
- 给写入型 subagent 增加独立 checkpoint、权限转发和合并策略。
- 把任务 owner 与 subagent id 更紧密地绑定，显示主 agent 和子 agent 的任务分工。

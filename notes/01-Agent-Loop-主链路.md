# Agent Loop 主链路

`agentlab/core/agent.py` 是 AgentLab 的主链路模块。它把用户输入、历史消息、模型回复、工具调用、权限判断、工具执行和 session 记录串成一个可测试的循环。

## 职责

`CodingAgent` 负责：

- 构造 system prompt 和历史上下文。
- 调用 `LLMProvider.complete()`。
- 把 provider 返回的 tool calls 转成工具执行。
- 在执行前调用权限策略。
- 需要人工确认时调用 TUI 传入的 `approve` callback。
- 通过 `emit` callback 向 TUI 发送结构化事件。
- 把 message、ui_event 和 checkpoint 写入 `SessionStore`。

它不负责：

- 终端渲染。
- provider 私有 API 细节。
- 具体工具实现。
- 权限策略本身。

这个边界能让 agent loop 在测试中用 fake provider、fake approval 和 noop emit 独立跑通。

## 一次 run 的流程

```text
用户输入
  -> _build_messages()
  -> session 记录 user message 和 run_started
  -> run_started event
  -> model_start / model_started event
  -> provider.complete(messages, tools, model)
  -> 记录 assistant message
  -> assistant_delta 占位 event
  -> assistant_message event
  -> 如果没有 tool_calls，run_finished event，返回最终文本
  -> 如果有 tool_calls，逐个处理：
       build_diff_preview()
       tool_requested event
       decide_tool_permission()
       DENY: 直接返回 denied tool result
       ASK: approval_requested / permission_requested event -> 等待 approve callback
       ALLOW/批准: tool_started event -> registry.run_validated()
       tool_finished event
       tool result 回填 messages
  -> 继续下一轮模型调用
```

循环上限由 `MAX_TOOL_STEPS` 控制，避免模型反复请求工具导致无限循环。

## 为什么事件和消息都写 session

`message` 是给模型恢复上下文用的语义记录，结构接近 chat completion messages。`ui_event` 是给 TUI 恢复结构化 transcript 用的展示记录，例如 run block、tool step、审批状态、diff preview 和最终 run 状态。

两类记录分开，是因为模型上下文和 UI 生命周期不是同一种数据。模型只需要 user/assistant/tool 语义，TUI 需要更细的过程事件。

## 事件兼容策略

TUI 新生命周期使用更明确的事件名：

```text
run_started
model_started
assistant_delta
assistant_message
tool_requested
permission_requested
tool_started
tool_progress
tool_finished
run_finished
run_failed
run_cancelled
```

为了不破坏旧测试和已有 session，agent loop 仍保留 `model_start` 和 `approval_requested`。TUI 会把旧事件映射到 `model_started` 和 `permission_requested`，新 session 会同时保留足够的 `ui_event` 供结构化恢复。

当前 provider 不是 streaming 接口，因此 `assistant_delta` 是占位事件，不承担真实 token 级渲染。后续补 streaming 时优先填充这个事件，而不是改 TUI 组件结构。

## 工具结果回填

工具结果通过 `ToolResult.to_model_content()` 转成：

```text
status=ok
...
```

这样模型可以看到工具是否成功、失败或被拒绝。拒绝也是一种正常工具结果，不会让 agent loop 崩溃，而是交给模型继续解释或调整方案。

## checkpoint 的当前位置

当前 `checkpoint()` 只在 `edit_file` 和 `write_file` 成功后记录 label 和文件路径，尚未保存旧内容，也没有 `/undo` 实现。因此它是未来 undo 的元数据入口，不是完整回滚机制。

## 测试重点

`tests/test_agent.py` 覆盖：

- 模型请求 read tool 后继续对话。
- 默认模式写文件需要审批。
- plan 模式只暴露只读工具并阻止写入。
- acceptEdits 模式写入并产生 checkpoint。
- 审批事件顺序。
- 权限拒绝和用户拒绝都不会执行工具。

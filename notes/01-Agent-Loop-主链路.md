# Agent Loop 主链路

`agentlab/core/agent.py` 是 AgentLab 的主链路模块。它把用户输入、历史消息、模型回复、工具调用、权限判断、工具执行和 session 记录串成一个可测试的循环。

## 职责

`CodingAgent` 负责：

- 构造 system prompt 和历史上下文。
- 调用 `LLMProvider.stream()`，必要时回退到 `complete()`。
- 把 provider 返回的 tool calls 转成工具执行。
- 在模型想结束时先经过 `VerificationGate`，只有持久目标场景才调用 `RunVerifier` 做无工具验收。
- 在执行前调用权限策略。
- 需要人工确认时调用 TUI 传入的 `approve` callback。
- 通过 `emit` callback 向 TUI 发送结构化事件。
- 把 `message`、`runtime_event`、`task_event`、`compaction`、apply transaction 和 legacy checkpoint 写入 `SessionStore`。

它不负责：

- 终端渲染。
- provider 私有 API 细节。
- 具体工具实现。
- 权限策略本身。

这个边界能让 agent loop 在测试中用 fake provider、fake approval 和 noop emit 独立跑通。

## 一次 run 的流程

```text
用户输入
  -> ContextManager.build_messages()
  -> session 记录 user message 和 run_started
  -> run_started event
  -> model_started event
  -> pre-model budget guard：如果 token 预算达到阈值，写入 compaction boundary 并改用压缩后的 active window
  -> provider.stream(messages, tools, model)
  -> 记录 assistant message
  -> assistant_delta event
  -> assistant_message event
  -> 如果没有 tool_calls，先进入 stop gate：
       普通 run: verification_skipped event -> run_finished event
       未完成 task: verification_skipped event -> 写入 synthetic system message -> run_continued event
       持久目标可验收: verification_started / verification_finished event
          complete: run_finished event，返回最终文本
          continue: 写入 synthetic system message，run_continued event，继续下一次主模型调用
          needs_input / blocked: run_paused event，保存暂停说明
  -> 如果有 tool_calls，先逐个做 preflight：
       tool_requested event
       decide_tool_permission()
       DENY: 直接生成 denied tool result
       ASK: permission_requested event -> 等待 approve callback
  -> ToolExecutor 批量执行：
       连续只读工具按顺序分段并发
       写工具始终串行
       第一次写工具或可变 shell 会启动 Git worktree sandbox
       sandbox active 后，写入、可变 shell 和后续读工具都以 sandbox 为 cwd
       tool_started / tool_progress / tool_finished event
       task 工具额外触发 task_created / task_updated / task_listed event
       tool result 回填 messages
       post-tool budget guard：工具结果让窗口超预算时先 compact
  -> run 收尾时检查 sandbox：
       无变化：discard worktree
       default：展示最终 diff，等待用户确认
       acceptEdits/auto：按模式自动 apply，auto 可先跑 sandbox verification commands
       apply 前检查主 workspace 同路径 dirty/untracked 冲突
       apply 成功写入 apply transaction，可被 /undo 撤销
  -> 继续下一次主模型调用
```

主模型调用上限由 `MAX_MODEL_CALLS` 控制，默认 `24`；工具步骤上限由 `MAX_TOOL_STEPS` 控制，默认 `80`。这两个值是保险丝，不是正常完成条件。普通 run 可以直接自然完成；持久目标则由 task 状态和 verification 共同判断目标是否满足。预算用尽时 run 会进入 `run_paused`，把下一步和未完成任务写回 session，方便用户恢复后继续。

## 为什么事件和消息都写 session

`message` 是给模型恢复上下文用的语义记录，结构接近 chat completion messages。`runtime_event` 是给 TUI 恢复结构化 transcript 用的标准生命周期事件，例如 run block、tool step、审批状态、shell 输出进度和最终 run 状态。`task_event` 是任务列表的后端状态账本，每次创建或更新任务都追加一条记录，恢复时重放成最新快照。`compaction` 则记录上下文压缩边界。

这些记录分开，是因为模型上下文、UI 生命周期和任务状态不是同一种数据。模型需要 user/assistant/tool 语义和最新 task snapshot，TUI 需要更细的过程事件，任务列表需要可恢复、可审计的状态变化。

## 任务列表在主链路中的位置

复杂任务不能只靠 assistant 文本里的 markdown checkbox，因为那种列表很难恢复、很难被后续模型轮次可靠读取，也无法和 TUI 状态同步。AgentLab 把任务列表升级成后端 Task Graph：

- `task_create` 创建单个任务或带依赖的任务图，无依赖任务默认 `ready`。
- `task_next` 让模型读到当前最适合推进的 ready task。
- `task_update` 更新 `in_progress`、`blocked`、`failed`、`completed` 等状态；完成必须带 evidence，或通过 `verify_commands` 生成命令证据。
- `task_replan` 用新任务替换坏掉的未完成任务，保留 supersedes 和 replan reason。
- `task_list` 和 `task_get` 让模型读回当前图状态。
- `SessionStore.latest_tasks()` 只从 `schema_version=2` 的 `task_event` 重放最新快照，旧事件作为 legacy 历史处理。
- `ContextManager` 每轮把精简 task graph snapshot 作为 system message 注入上下文。

这些工具被标记为 read-only，是因为它们不会修改 workspace 文件或运行命令；它们只修改 AgentLab 自己的 session 状态。因此 plan 模式下也允许使用 task 工具。

## 上下文压缩在主链路中的位置

每轮模型调用前，`ContextManager` 会估算 active window token 使用量。达到 `compact_trigger_ratio` 后，agent 会生成 anchored summary 并追加 `compaction` event，然后用摘要加近期消息继续调用模型。

压缩现在有三道运行时 gate：

- `pre_model`：模型调用前检查历史是否过大。
- `post_tool`：工具结果写入后检查大输出是否让下一轮调用爆窗。
- `on_context_overflow`：provider 报 context overflow 时压缩并 retry 一次。

压缩不是删除历史，而是建立边界：

- JSONL 继续保留完整 transcript。
- 模型窗口只携带最新 anchored compaction summary 和 token budget 内的 recent tail。
- 旧的大工具结果在 active window 中替换成 hash、行数、文件 metadata 和 `context_cleared` 标记，并重新计算 token 估算。
- provider 原生压缩通过 `LLMProvider.compact_context()` 预留；如果 provider 返回 opaque item，AgentLab 原样写入 `compaction.opaque_state`，不自行解释。

这样主链路仍保持 provider-agnostic：DeepSeek 使用模型摘要或本地摘要 fallback，后续 OpenAI Responses 或 Anthropic context editing 可以在 provider 层接入。

## 事件兼容策略

TUI 新生命周期使用更明确的事件名：

```text
run_started
model_started
assistant_delta
assistant_message
verification_started
verification_finished
verification_skipped
run_continued
tool_requested
permission_requested
tool_started
tool_progress
tool_finished
task_created
task_updated
task_listed
sandbox_started
sandbox_diff_ready
sandbox_apply_requested
sandbox_applied
sandbox_discarded
sandbox_apply_failed
undo_applied
run_finished
run_paused
run_failed
run_cancelled
```

旧 session 已清理，本版事件命名不再兼容旧 lifecycle 字段。

当前实现已经优先走 streaming；若 provider 在首个 event 之前失败，会回退到 `complete()`。如果是 context overflow，会穿透 fallback 逻辑，进入 compact + retry。若已经发出 delta 后再失败，则当前 run 以 provider error 收口。

## 工具结果回填

工具结果通过 `ToolResult.to_model_content()` 转成：

```text
status=ok
...
```

这样模型可以看到工具是否成功、失败或被拒绝。拒绝也是一种正常工具结果，不会让 agent loop 崩溃，而是交给模型继续解释或调整方案。

## Git worktree sandbox 的位置

当前写入主流程已经从“先改主 workspace，再靠 checkpoint 回滚”升级为“先改 worktree sandbox，最终 apply transaction”。这样做的核心目的不是对抗恶意命令，而是让用户确认前主 workspace 不被改动。

触发条件：

- `write_file`、`edit_file`、`batch_replace` 第一次实际执行前启动 sandbox。
- 需要审批的可变 `run_shell` 批准后也进入 sandbox。
- sandbox active 后，只读工具也读 sandbox，保证模型能看到自己刚改过的文件。
- `plan` 模式不创建 sandbox，继续只允许只读工具和白名单探索 shell。

run 收尾时，`CodingAgent._finalize_sandbox()` 会收集最终 changed files 和 unified diff。`default` 等用户确认，`acceptEdits` 自动 apply，`auto` 可先执行 `sandbox_verify_commands`。apply 前会再次检查主 workspace 同路径是否 dirty/untracked；有冲突就拒绝 apply。成功 apply 后，`SessionStore.record_apply_transaction()` 记录 before/after 内容、存在状态和 hash，`/undo` 用它做安全撤销。

`checkpoint()` 和 `/rewind` 仍保留，但只作为 legacy 能力服务旧 session。新写入链路不再依赖 checkpoint 作为主安全机制。

## 测试重点

`tests/test_agent.py` 覆盖：

- 模型请求 read tool 后继续对话。
- 默认模式写文件需要审批。
- plan 模式按 tool annotation 只暴露只读工具并阻止写入。
- acceptEdits 模式写入 sandbox，并自动 apply 产生 transaction。
- default 模式最终 diff 确认、非 git repo fail closed、dirty 目标前置拒绝、最终 apply 冲突拒绝、`/undo` 安全撤销。
- stream fallback、context overflow retry、session remember、任务状态事件、自动 compaction、post-tool compaction、`/compact`、`/compact list/show`、legacy `/rewind` 和 `/agents` 的命令行为。
- verification gate 的普通跳过、未完成任务保护、RunVerifier 的 complete / continue / needs_input / blocked、model-call budget 暂停、tool budget 暂停和 JSON 失败 fallback。
- 审批事件顺序。
- 权限拒绝和用户拒绝都不会执行工具。

# Agent Loop 主链路
✅6.27读完

`agentlab/core/agent.py` 是 AgentLab 的主链路模块。它把用户输入、历史消息、模型回复、工具调用、权限判断、工具执行和 session 记录串成一个可测试的循环。

## 职责

`CodingAgent` 负责：

- 构造 **system prompt** 和**历史上下文**。
- 调用 `LLMProvider.stream()`，必要时回退到 `complete()`。
- 把 **provider 返回的 tool calls** 转成工具执行。
- 在模型想结束时先经过 `VerificationGate`，**只有持久目标场景才调用 `RunVerifier` 做无工具验收**。
- 在**执行前调用权限策略**。
- 需要**人工确认**时调用 TUI 传入的 `approve` callback。
- 通过 `emit` callback **向 TUI 发送结构化事件**。
- 把 `message`、`runtime_event`、`task_event`、`compaction`、apply transaction 和 legacy checkpoint **写入 `SessionStore`**。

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

上面的伪代码适合拿来对照实现，但第一次读时很容易陷进事件名和分支里。可以先把一次 run 理解成下面这段“大白话版本”：

### 人话版：一次 run 到底发生了什么

1. 用户先提一个请求，agent 把“这次要做什么”准备好。

   这里不只是把用户原话丢给模型，还会把 system prompt、历史消息、最近任务状态、必要的压缩摘要一起整理成这轮真正发给模型的上下文。也就是说，模型看到的不是一句裸的用户输入，而是一份“带背景材料的任务说明”。

2. 正式开跑前，session 和 TUI 先记一笔“这一轮开始了”。

   这样做不是装饰，而是为了两件事：第一，崩了也知道这轮 run 开始过；第二，TUI 能按结构化事件恢复界面，而不是只能靠拼聊天记录猜现场。

3. agent 开始请求模型，但在**发请求前会先看一眼上下文是不是已经太大了**。

   如果历史太长、token 快爆了，就先做一次上下文压缩，再把“压缩后的当前窗口”发给模型。这个动作的意思不是删历史，而是把旧内容改写成摘要，把模型这次真正需要带着走的信息缩短。

4. 模型开始回复。这里先不关心它答得对不对，只看它想怎么继续。

   **模型通常有两种选择**：
   - 直接给一段 assistant **回复**，表示“我现在想回答”
   - 发出 **tool call**，表示“我还得先查文件、跑命令、更新任务，再回来继续说”

5. 如果模型**这轮没有要工具，不代表 run 一定结束了**。

   这是很多人第一次看 agent loop 时最容易误解的地方。对普通聊天来说，没有 tool call 往往就结束了；但对 coding agent 来说，还要多问一句：它是真的做完了，还是只是“口头上说做完了”？

6. 所以没有 tool call 时，会先走一层 stop gate。

   这层 gate 干的事很像“临门再检查一次”：
   - 如果只是**普通问答，直接结束**，那就结束。
   - 如果 session 里还**有没完成的 task**，那不能轻易收工。agent 会补一条 system message，**提醒模型还有事情没做完，然后继续下一轮**。
   - 如果这是一个**需要验收的持久目标，就再走 verifier，让一个不带工具的验收模型判断**：是真的完成了，还是应该继续，还是需要用户补输入。

7. 如果模型这轮发了 tool call，agent 也不会立刻傻乎乎执行。

   它会先做 preflight，也就是“**执行前检查**”。核心问题是：这个工具能不能用？需不需要拦一下？需不需要问用户？

8. preflight 里最关键的是权限判断。

   这里会调用统一的权限策略：
   - 明确**不允许**的工具，直接拒绝，生成一个 denied 的工具结果回给模型。
   - 需要**人工确认**的工具，先发 `permission_requested` 事件，再等 TUI 的 approve callback。
   - 明确**允许**的工具，才会真的进入执行阶段。

   这里一个很重要的设计是：拒绝不是异常。模型会收到“这个工具没被允许”的结果，然后自己决定换方案、解释原因，或者继续问用户。

9. 真正执行工具时，也不是所有工具一股脑并发乱跑。

   AgentLab 会按副作用来分：
   - 连续**只读工具可以分段并发**，提高效率。
   - **写工具一定串行，避免同时改文件把状态搞乱**。
   - task 工具虽然会改 session 状态，但不改 workspace 文件，所以仍然属于 read-only 能力视角。

10. 一旦**第一次出现真正会改文件的操作**，agent 会先**把现场切到 Git worktree sandbox**。

   这一步非常关键。它的意思不是“先改了再后悔”，而是“**先在隔离副本里改，最后再决定要不要合并回主工作区**”。这样用户确认前，主 workspace 还是干净的。

11. sandbox 启动后，后续工具看到的世界也会切过去。

   例如模型先写了一个文件，又马上读这个文件确认内容。如果读的还是主 workspace，就会读不到刚才的修改。所以 **sandbox 一旦激活，后续写工具、可变 shell，连只读工具也都要在 sandbox 里跑**，保证模型看到的是同一个现场。

12. 工具执行过程中，**agent 会不断发事件、记录结果，再把结果回填给模型**。

   这就是为什么 TUI 能实时显示 tool started、progress、finished，也为什么下一轮模型能“记住自己刚刚读到了什么、改了什么、失败了什么”。

13. **工具结果回填后，还要再看一眼上下文预算**。

   因为很多时候不是聊天历史太长，而是某个工具一下返回了大段日志、大文件内容，把上下文顶爆了。所以 post-tool 还要再做一次 budget guard，**必要时先 compact**，再继续下一轮模型调用。

14. 如果 run 里**发生过写操作**，最后不能直接悄悄结束，还要做 **sandbox 收尾**。

   收尾阶段会看几件事：
   - sandbox 里到底有没有实际改动
   - 当前权限模式是 default、acceptEdits 还是 auto
   - 主 workspace 同路径文件有没有新冲突

   只有这些都过了，改动才会真正 apply 回主 workspace。

15. **apply 成功后，还会额外记录一笔 transaction**。

   这笔记录是为了让 `/undo` 只撤销这次应用到主工作区的代码改动，而不是把整个对话历史一起倒回去。也就是说，**代码回滚和 conversation 历史在这里是分开建账的**。

16. 如果还没完成，agent 就带着新的上下文继续下一次主模型调用。

   所以**一次 run 的本质**不是“一问一答”，而是**一个 while loop**：模型说一句，可能调工具，工具结果再喂回去，模型继续判断，直到真的完成、暂停、失败，或者命中预算保险丝。

如果你想用一句最短的话记住这段流程，可以记成：

> 一次 run 就是：先组织上下文问模型；模型要么回答，要么要工具；工具执行前先过权限和审批，执行后把结果喂回模型；涉及写入时先放进 sandbox；最后再决定是真结束，还是继续下一轮。

**主模型调用上限由 `MAX_MODEL_CALLS` 控制，默认 `24`**；**工具步骤上限由 `MAX_TOOL_STEPS` 控制，默认 `80`**。这两个值是保险丝，不是正常完成条件。普通 run 可以直接自然完成；持久目标则由 task 状态和 verification 共同判断目标是否满足。**预算用尽时 run 会进入 `run_paused`，把下一步和未完成任务写回 session，方便用户恢复后继续**。

## 为什么事件和消息都写 session

`message` 是给模型恢复上下文用的语义记录，结构接近 chat completion messages。`runtime_event` 是给 TUI 恢复结构化 transcript 用的标准生命周期事件，例如 run block、tool step、审批状态、shell 输出进度和最终 run 状态。`task_event` 是任务列表的后端状态账本，每次创建或更新任务都追加一条记录，恢复时重放成最新快照。`compaction` 则记录上下文压缩边界。

这些记录分开，是因为模型上下文、UI 生命周期和任务状态不是同一种数据。模型需要 user/assistant/tool 语义和最新 task snapshot，TUI 需要更细的过程事件，任务列表需要可恢复、可审计的状态变化。

## 任务列表在主链路中的位置

复杂任务不能只靠 assistant 文本里的 markdown checkbox，因为那种列表很难恢复、很难被后续模型轮次可靠读取，也无法和 TUI 状态同步。**AgentLab 把任务列表升级成后端 Task Graph**：

- `task_create` 创建单个任务或带依赖的任务图，无依赖任务默认 `ready`。
- `task_next` 让模型读到当前最适合推进的 ready task。
- `task_update` 更新 `in_progress`、`blocked`、`failed`、`completed` 等状态；**完成必须带 evidence**，或通过 `verify_commands` 生成命令证据。
- `task_replan` **用新任务替换坏掉的未完成任务**，保留 supersedes 和 replan reason。
- `task_list` 和 `task_get` 让模型读回当前图状态。
- `SessionStore.latest_tasks()` 只从 `schema_version=2` 的 `task_event` 重放最新快照，旧事件作为 legacy 历史处理。
- `ContextManager` **每轮把精简 task graph snapshot 作为 system message 注入上下文**。

这些工具被标记为 read-only，是因为它们不会修改 workspace 文件或运行命令；它们只修改 AgentLab 自己的 session 状态。因此 plan 模式下也允许使用 task 工具。

## 上下文压缩在主链路中的位置

每轮模型调用前，`ContextManager` 会估算 active window token 使用量。达到 `compact_trigger_ratio` 后，agent 会生成 anchored summary 并追加 `compaction` event，然后用摘要加近期消息继续调用模型。

**压缩现在有三道运行时 gate**：

- `pre_model`：**模型调用前**检查历史是否过大。
- `post_tool`：**工具结果写入后**检查大输出是否让下一轮调用爆窗。
- `on_context_overflow`：**provider 报 context overflow 时压缩并 retry 一次**。

压缩不是删除历史，而是建立边界：

- JSONL 继续保留完整 transcript。
- **模型窗口**只携带**最新 anchored compaction summary** 和 **token budget 内的 recent tail**。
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

这样模型可以看到工具是否成功、失败或被拒绝。**拒绝也是一种正常工具结果，不会让 agent loop 崩溃，而是交给模型继续解释或调整方案**。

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

# Git Worktree Sandbox 设计

AgentLab 之前的写入保护是 checkpoint：写工具真正修改文件前，把目标文件的旧内容备份一份。这个方案很容易解释，也能支持 `/rewind`，但它有一个根本问题：主 workspace 已经被改了，之后才谈“能不能回滚”。

Git worktree sandbox 的目标是把这个顺序反过来：先在隔离 worktree 里改，等 run 结束时把最终 diff 给用户或模式策略确认，确认后才 apply 回主 workspace。这样用户拒绝时，不需要把主 workspace 从“已被改过”的状态恢复回来，而是直接删除 sandbox。

一句话讲：checkpoint 是“改完后备份回滚”，worktree sandbox 是“先在旁边改，最后选择是否合并”。

## 为什么从 checkpoint 升级

checkpoint 的限制主要有四个：

- 它只能覆盖明确声明目标路径的写工具，shell 命令造成的文件变化不好记录。
- 主 workspace 会先发生变化，如果中途用户打开文件或另一个进程修改文件，状态会变复杂。
- 多个工具连续修改同一批文件时，用户最终想看的其实是 run 的最终 diff，而不是每一步的局部 diff。
- 回滚靠旧内容覆盖当前文件，如果用户在 apply 后又改了同一个文件，容易误伤后续改动。

worktree sandbox 改成每个 run 一个独立目录。模型可以在里面连续写文件、读自己刚写的内容、运行命令。主 workspace 保持不动，直到最终 apply。apply 成功时记录 transaction，后续 `/undo` 只撤销这次 transaction，并用 hash 判断当前文件是否仍然等于 apply 后状态。

## 核心概念

**sandbox worktree** 是 `.agentlab/worktrees/<session_id>/<run_id>/` 下的 detached git worktree。v1 只支持 `sandbox_worktree_base="head"`，也就是基于当前 `HEAD` 创建，不从 `origin/HEAD` 拉 fresh base。传入其他 base 会 fail closed。

**active sandbox** 表示本 run 已经启动 worktree。启动后，写工具、需要确认的可变 shell、以及后续只读工具都使用 sandbox cwd。这样模型看到的是“自己刚改过的世界”。

**final diff** 是 run 收尾时从 sandbox 最终状态和主 workspace 当前状态之间生成的 unified diff。它代表本 run 最终要 apply 的真实结果。

**apply transaction** 是 apply 成功后的代码事务记录，保存在 `.agentlab/apply_transactions/<session_id>/<tx_id>.json`。它保存每个文件的 before/after 内容、是否存在和 hash。

**legacy checkpoint** 仍然存在，但只服务旧 session 和 `/rewind`。新写入主流程不再依赖 checkpoint。

## 运行流程

一次 run 的 sandbox 流程如下：

```text
模型请求工具
  -> 权限层先判断 ALLOW / ASK / DENY
  -> DENY 直接拒绝
  -> ASK 等用户确认
  -> 第一次写工具或可变 shell 执行前创建 worktree
  -> 工具在 sandbox cwd 中运行
  -> sandbox active 后，读工具也读 sandbox
  -> run 收尾时收集 changed files 和 final diff
  -> 按权限模式决定自动 apply 还是人工确认
  -> apply 前做最终冲突检测
  -> apply 成功后记录 apply transaction
  -> 解锁并删除 worktree
```

如果当前目录不是 git repo，写入会 fail closed：不创建 sandbox，也不会 fallback 到旧 checkpoint 直写。原因是 v1 的语义就是“所有写入必须能进入 worktree sandbox”，非 git repo 下无法满足这个约束。

## 模式语义

`default` 模式分两段确认。第一段是工具权限确认：是否允许某个写工具或 shell 在 sandbox 里执行。第二段是 run 收尾的最终 diff 确认：是否把整个 sandbox 结果 apply 回主 workspace。

`acceptEdits` 会自动批准普通文件写入，并在 run 收尾自动 apply。敏感路径仍然走权限层 ask/deny，不会因为 acceptEdits 绕过。

`auto` 也会自动 apply。如果配置了 `sandbox_verify_commands`，会先在 sandbox cwd 里运行验证命令；验证失败时不自动 apply，而是降级为人工确认最终 diff。

`plan` 不创建 worktree sandbox，不允许写工具。白名单探索 shell 仍在主 workspace 执行，但会跑在 read-only OS shell sandbox 里，防止命令写 workspace、读凭据或访问网络。

## 两阶段冲突检测

冲突检测分两阶段。

第一阶段在工具执行前，只看这个工具显式目标路径。例如 `write_file(path="app.py")` 会先检查主 workspace 的 `app.py` 是否 dirty 或 untracked。如果目标已经被用户改过，就拒绝这个工具，避免 sandbox 基于旧 `HEAD` 覆盖用户当前工作。

第二阶段在最终 apply 前，看 sandbox 最终 changed files。这个阶段主要覆盖 shell 产生的文件变化，因为 shell 没有明确声明目标路径。如果主 workspace 同路径此时 dirty 或 untracked，就拒绝 apply。

这两个阶段允许无关 dirty 文件存在。比如用户手动改了 `notes.md`，agent 在 sandbox 里新建 `app.py`，二者不冲突，可以正常 apply。

## Apply Transaction 和 Undo

apply transaction 记录的是“这次 apply 对哪些文件做了 before -> after 变化”：

```json
{
  "transaction_id": "tx-...",
  "label": "run:<run_id>",
  "files": [
    {
      "path": "app.py",
      "before_exists": true,
      "before_content": "...",
      "before_hash": "...",
      "after_exists": true,
      "after_content": "...",
      "after_hash": "..."
    }
  ]
}
```

`/undo latest` 找到最近 transaction，然后逐个文件检查当前状态：

- 如果 transaction 后文件应该存在，当前文件必须存在且 hash 等于 `after_hash`。
- 如果 transaction 后文件应该不存在，当前路径不能被重新创建。
- 检查通过后，才把文件恢复为 `before_content`，或删除当时新建的文件。

这个设计的重点是“不覆盖用户后续改动”。如果 apply 后用户又手动改了同一个文件，undo 会拒绝，让用户自己决定怎么处理。

## TUI 事件

sandbox 相关事件包括：

- `sandbox_started`：worktree 已创建。
- `sandbox_diff_ready`：最终 diff 已收集。
- `sandbox_apply_requested`：需要用户确认最终 diff。
- `sandbox_applied`：apply 成功，包含 `transaction_id`。
- `sandbox_discarded`：无变化或用户拒绝，worktree 已丢弃。
- `sandbox_apply_failed`：二进制、冲突或其他 apply 失败。
- `undo_applied`：`/undo` 已撤销 transaction。

TUI 在 `default` 模式下会把最终 diff 渲染成一个合成的 `sandbox_apply` tool step。这样用户看到的是整个 run 的最终结果，而不是某一步工具的预测 diff。

## Subagent 关系

主 run 中通过 `dispatch_subagent` 启动的写入型 subagent 会复用主 run 的 sandbox。这样子 agent 可以在自己的上下文里读写文件，但最终 diff 仍然回到主 run 统一确认或自动 apply。

独立运行的 subagent 如果没有父 sandbox，会自己创建 sandbox。只有 `acceptEdits` 或 `auto` 这类可自动 apply 的模式会在 subagent 收尾时 apply；否则会丢弃并把风险写入结果。

## 安全边界

worktree sandbox 不是 OS 进程沙箱。它本身不能限制：

- 进程访问网络。
- 命令读写 workspace 外的绝对路径。
- 系统调用、子进程和外部服务副作用。
- 恶意命令对用户机器造成影响。

所以权限层和 OS shell sandbox 仍然必须存在。workspace path guard、敏感路径 ask/deny、危险 shell deny 都在 worktree 之前发生；`run_shell` 还会经过 macOS Seatbelt profile 限制文件读写和网络。worktree 解决的是“写入不要直接落在主 workspace”和“最终 apply 前能看 diff、查冲突、记录 undo”，OS shell sandbox 解决的是“命令运行时的进程权限”。

未来如果要支持 Linux/Windows，可以在 worktree 外再套 bubblewrap、Docker、devcontainer 或 Windows/WSL 后端。那一层解决跨平台进程权限问题，worktree 仍然可以保留为代码 diff 和 apply transaction 的基础。

## 测试边界

当前测试覆盖：

- sandbox 创建、diff、apply transaction 和 discard。
- `write_file`、`edit_file`、`batch_replace` 只通过 sandbox apply 修改主 workspace。
- 非 git repo 写入 fail closed。
- `default` 最终 diff 拒绝时不修改主 workspace。
- `acceptEdits` 自动 apply 并记录 transaction。
- `/undo latest` 恢复 apply 前状态，after hash 不匹配时拒绝。
- 无关 dirty 文件允许，dirty target 文件执行前拒绝。
- shell 造成的最终冲突在 apply 前拒绝。
- 可变 shell 在 OS sandbox 中执行，只能写 worktree 和 runtime 临时目录。
- `auto` verification 失败时降级为人工确认。
- legacy `/rewind` 仍能处理旧 checkpoint。

## 当前限制

v1 只支持文本文件 apply。二进制文件变化会 fail closed。这样做是为了避免在没有二进制 patch/merge 语义时悄悄覆盖文件。

v1 只基于当前 `HEAD` 创建 worktree，不做 Claude Code 那种从 `origin/HEAD` 或 fresh clone 起步的策略。原因是 AgentLab 当前更重视本地 MVP 可解释性，先保证用户当前 repo 的写入隔离和 undo 语义清楚。

`/undo` 只撤销代码 transaction，不回退 conversation。conversation 仍然 append-only 保留；legacy `/rewind` 可以处理旧 checkpoint + conversation，但它不是新写入主流程。

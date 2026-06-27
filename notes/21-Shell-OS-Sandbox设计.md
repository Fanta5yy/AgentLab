# Shell OS Sandbox 设计

AgentLab 早期的 shell 安全主要靠正则判断：`rg`、`git diff` 这类命令直接允许，`rm -rf`、`sudo` 直接拒绝，其余命令询问用户。这个方案容易讲清楚，但有一个明显短板：用户一旦批准命令，进程本身仍然是普通本机进程，可以访问网络、读凭据、写 workspace 外的路径。

Shell OS Sandbox 的目标是补上这层进程边界。权限判断仍然负责“要不要让 agent 发起这个动作”，Git worktree 仍然负责“代码改动先落在哪里、最后怎么 apply”，OS sandbox 负责“命令运行时能读写哪些路径、能不能联网”。

一句话讲：worktree sandbox 管代码 diff，OS shell sandbox 管进程权限。

## 核心概念

**ShellPolicyReport** 是 shell 命令的结构化分类结果。它记录：

- `risk`：`read_only`、`write`、`network`、`dangerous` 或 `unknown`。
- `permission_decision`：`allow`、`ask`、`deny`。
- `needs_worktree`：命令是否可能写 workspace，是否需要先启动 Git worktree。
- `workspace_write`：Seatbelt profile 是否允许写当前执行目录。
- `network`：命令是否有网络意图。
- `network_allowed`：本次 profile 是否真的放开网络。
- `sandbox_backend`：当前使用 `seatbelt` 还是 `off`。
- `reason`：为什么这样分类，给审批 UI 和调试用。

这样做比直接返回 `ALLOW/ASK/DENY` 更适合 shell。因为 shell 的风险不是一个布尔值：`curl` 是网络风险，`python -c` 可能是写入风险，`pytest` 是测试命令但也会写缓存。结构化结果能让 executor、TUI、session remember 和测试都基于同一份判断。

## 配置入口

shell 配置按下面顺序加载，后面的覆盖前面的显式字段：

```text
~/.agentlab/config.toml
agentlab.toml
.agentlab/local.toml
CLI / runtime override
```

当前支持：

```toml
[shell]
sandbox_backend = "auto"   # auto | seatbelt | off
network_policy = "deny"    # deny | ask | allow
auto_allow_sandboxed = true
allow = ["npm run lint"]
ask = ["python scripts/"]
deny = ["pytest --update-snapshots"]
```

规则优先级固定是 `deny > ask > allow > built-in classifier`。`off` 只允许配合 `bypassPermissions` 使用；普通模式下配置 `off` 会启动失败。这是为了避免用户以为自己仍在安全模式，其实 shell 已经退回普通 subprocess。

## 运行流程

一次 `run_shell` 的流程是：

```text
模型或 TUI 发起 run_shell
  -> ShellPolicyReport 分类
  -> 权限模式决定 allow / ask / deny
  -> 如果需要写 workspace，先启动 Git worktree
  -> ShellRunner 生成 Seatbelt profile
  -> 用 sandbox-exec /bin/zsh -lc 执行命令
  -> stdout/stderr 流式写入 tool progress
  -> run 结束时 worktree diff 走原来的 apply / discard 流程
```

TUI 的 `!cmd` 快捷入口也走同一套 `ToolExecutor + ShellRunner + GitWorktreeSandbox`，不再直接调用工具 registry。这样用户手打 shell 和模型发起 shell 的权限、sandbox 和最终 diff 行为一致。

`sandbox_verify_commands` 也走同一个 shell runner。区别只是它已经在 worktree cwd 中运行，并且默认不放开网络。

## Seatbelt Profile

macOS v1 使用 `/usr/bin/sandbox-exec`。默认策略是：

- 允许读取系统工具链路径，例如 `/bin`、`/usr`、`/System`、`/Library`，以及当前进程 `PATH` 中的工具目录。
- 允许读取 workspace 和当前执行目录。
- 只允许写 AgentLab 为本次 shell 创建的 runtime temp 目录。
- 对可变命令，额外允许写当前 worktree cwd。
- 默认拒绝网络；只有 `network_policy="ask"` 审批通过或 `network_policy="allow"` 时才放开。
- 拒绝读写 `.env*`、`.agentlab/sessions`、`.agentlab/apply_transactions`、SSH key、云厂商凭据、Docker/Git/npm/pypi 常见凭据文件。
- 运行环境使用最小 env，清理 `*_KEY`、`*_TOKEN`、`*_SECRET`、`*_PASSWORD` 这类敏感变量，并给命令一个独立 `HOME` 和 `TMPDIR`。

这里的重点是“默认不给命令真实家目录和真实凭据”。很多本地工具会尝试读 `~/.npmrc`、`~/.aws` 或 `.env`，v1 选择 fail closed，让用户明确决定是否换模式或调整配置。

## 权限模式语义

`plan` 只允许只读探索 shell，比如 `rg`、`git status`、`git diff`、`git log`、`git show`、`pytest`。重定向、安装、格式化、迁移、删除、移动、提交、推送、网络命令直接拒绝。即使允许执行，也必须跑在 read-only Seatbelt profile 里。

`default` 允许只读 shell 自动运行；未知、可变或需要写 workspace 的命令先询问。用户批准后，命令写入 worktree，最后仍要确认最终 diff。

`acceptEdits` 和 `auto` 会自动允许 sandbox 能约束住的可变命令。最终是否 apply 仍沿用 Git worktree 策略：`acceptEdits` 自动 apply，`auto` 可以先跑 verification，失败后降级人工确认。

`bypassPermissions` 是逃生口。只有这个模式能配合 `shell_sandbox_backend="off"` 退回普通 shell。

## 和 Git Worktree Sandbox 的关系

这两层解决的问题不同：

- OS shell sandbox：限制进程运行时能读、写、联网的范围。
- Git worktree sandbox：把代码改动放到旁边的 detached worktree，最后生成 diff、查冲突、记录 apply transaction。

所以它们不是替代关系。可变 shell 会先进入 worktree，再由 Seatbelt 限制进程只能写 worktree 和临时目录。这样即使命令写了文件，主 workspace 也不会在最终 apply 前变化。

## 当前限制

v1 只承诺 macOS。非 macOS 或缺少 `sandbox-exec` 时，普通模式下需要 shell sandbox 的命令 fail closed。Linux bubblewrap、Windows/WSL、Docker/devcontainer 后端都留作后续演进。

Seatbelt 不是完整容器。它可以限制文件和网络，但不能解决所有供应链风险，也不能理解命令语义。比如测试命令可能写缓存，包管理器可能需要网络，某些工具可能因为读不到真实 home 或凭据而失败。这些失败是预期边界，不应该偷偷降级成普通 shell。

网络策略当前是开关级别：deny、ask、allow。还没有 Claude Code 那种域名级 allowlist，也没有按命令持久授权。

旧 session 中基于 `run_shell + 风险等级` 的审批记忆不迁移。新 key 使用规范化命令、network/write profile 和 backend，避免一次批准泛化到另一类 shell 行为。

## 测试边界

当前测试覆盖：

- shell policy 在 `plan`、`default`、`auto` 下的 allow/ask/deny。
- 配置文件优先级和 `deny > ask > allow` 规则。
- session remember key 不再只按风险等级泛化。
- macOS Seatbelt read-only profile 拒绝 workspace 写入。
- `.env` 读被拒绝。
- 默认网络被拒绝。
- 可变 shell 在 worktree 中写文件，主 workspace 在 apply 前不变。
- `!cmd` 快捷入口复用同一条工具执行链路。

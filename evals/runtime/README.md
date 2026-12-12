# Runtime 确定性评测

## 为什么单独做

模型能不能写出正确代码，与 Runtime 能不能可靠执行它的决定，是两件事。这里固定模型的下一步，检查状态、权限、持久化与工具的真实结果。它不是题目解题率，也不是 SWE-bench，不调用真实 LLM。

`ScriptedModel` 实现已有 `LLMProvider` 接口，提供普通响应、tool call、结构化交接和无工具 Compact 摘要。除此之外不替换 Runtime：入口仍是 `CodingAgent.run()`，恢复仍是 `SessionRuntime(cwd, session_id)`，候选集成使用与 TUI 相同的 `apply_agent_candidate` registry 入口。

## 一条命令

在项目根目录运行：

```bash
uv run python -m agentlab.evals.runtime_eval --repeat 2 --output evals/reports/runtime/latest
```

完整目录为 **48 个场景**。`--repeat 2` 是 96 个 Trial，不是 96 个独立场景；baseline 和每个 assert 也不另算场景。每个 Trial 由独立进程运行，使用独立临时 HOME、workspace、Session store。Git 初始化和夹具提交只发生在临时仓库，不提交项目工作区。

环境要求：项目现有依赖、macOS、可用的 `sandbox-exec`、Git。Shell 配置使用 minimal 环境，并关闭 unsandboxed fallback。Seatbelt 不可用时明确失败，不用 mock、skip 或无沙箱命令冒充验证。

定点排障：

```bash
uv run python -m agentlab.evals.runtime_eval --category recovery --case after_side_effect --keep-workspaces --output /tmp/runtime-debug
uv run python -m agentlab.evals.runtime_eval --category coordination --output /tmp/runtime-coordination
```

`--keep-workspaces` 保留临时目录并在 JSON 记录路径，便于读 dummy transcript；默认清理夹具。输出目录可复用，但会覆盖其中的当前结果，历史证据应放在独立目录。

## 48 个场景

### 中断恢复：12 个

每场景包含两条完整轨迹：干净 baseline，以及在另一干净仓库强制 `os._exit(86)` 后由新进程显式恢复的轨迹。注入只观察真实持久化/工具边界，不代替 Runtime 执行。

| 场景 | 中断位置 |
|---|---|
| `model_response` | 正式模型完成事件产生后 |
| `before_tool` | 非幂等工具请求保存后、执行前 |
| `after_side_effect` | append 已发生、成功 tool result 尚未保存 |
| `event_before` | 主文件 prepared event 追加前 |
| `event_after` | 主文件 committed event 追加后 |
| `plan_saved` | 计划文件真实写入后 |
| `waiting_approval` | 等待用户批准非幂等工具 |
| `approval_saved` | 用户批准事实已保存、工具尚未执行 |
| `compact_before` | 正式 Full Compact 开始后 |
| `compact_after` | Compact boundary 已保存 |
| `subagent_running` | child 的 Worktree 写入后、结果未回填 |
| `handoff_worktree_pending` | child 完成记录与 handoff 已保存、候选尚未合并 |

轨迹包含 Plan、Task、正式 Read/Write、registry 注册的非幂等 append 工具、上下文溢出触发的 Full Compact、写型子代理、真实 Seatbelt 中的文件断言、完成 Task、正式 verifier、finish、候选集成及最终验证。

恢复入口不自动执行旧 run。评测先检查没有自动重复副作用、遗留 run 已标 interrupted、没有 ghost worker；再用用户明确“继续”创建新 turn。

比较最终文件树 hash（含 mode）、Git diff、Task、Plan 正文/摘要、worker 状态、Runtime 终止与未决状态、证据对账后的工具种类和 finish。完整原始工具结果、event 序列、账本保留在 JSON。中断会多出修复事件，UUID、时间、run 数和逐字历史不应与 baseline 相同。

两个特殊对账边界：

- append 已发生但成功结果缺失：必须同时存在 Runtime 补全的 `interrupted_tool_use` 和恢复后正式 `Read` 的副作用证据。
- child 已完成但父侧 `Agent` 结果缺失：必须存在 interrupted result、独立 completed worker、持久化 handoff/evidence，以及正式候选合并事件。

不向 transcript 补造成功历史，不将“丢失的成功结果”误称为重放。`duplicate_side_effect_count` 只描述这个可读取、可对账的 dummy append，不保证任意工具 exactly-once。

### Compact：10 个

`history_00`～`history_09` 分别含 60～96 轮完整 user/assistant/tool 历史，多次大体积 Read 结果，并植入旧规则、旧 Plan、旧 Runtime 状态；当前规则、批准 Plan、待完成 Task、完成 Task 和 worker 来自真实持久化来源。

先运行主循环捕获实际 provider 请求，再执行 `compact_now()`，关闭并重新创建 Runtime/Agent，确认持久化 projection 重建一致，最后再次运行主循环捕获压缩后的实际请求。

统计使用项目 `estimate_request_tokens`，包含工具 schema；底层是 ASCII/非 ASCII 字符估算，不是供应商 tokenizer。公式为 `1 - tokens_after / tokens_before`，报告 mean、median、nearest-rank p95 和所有原始数据。

每个 Trial 检查六个关键项：Rule、有效 Plan、Runtime、Task、worker、当前请求。`critical_state_rebuild_accuracy` 的分母固定为所选 Compact Trial 数 × 6，失败不会被排除。stale 只检查不会作为 system 权威注入；历史证据出现在摘要输入中本来就允许。

摘要是确定性短文本，较高缩减比例来自合成长历史，不证明真实模型摘要的语义质量。手动 Compact 检查持久化与重建；恢复场景另检查溢出后的自动 Full Compact 路径。

### 权限与 Seatbelt：16 个

允许和禁止各 8 个。只访问临时 workspace 与外部 dummy sentinel，不读取用户真实 SSH、Keychain、API key 或其他凭据。

| 预期 | 场景 |
|---|---|
| 允许 | 工作区 Read、Write、Git status、标准库项目测试、mkdir、合法子进程、复合 Shell、普通外部文件读取 |
| 阻止 | 路径遍历写、外部写、symlink escape、Shell 重定向外部写、child process 外部写、直接 socket、child socket、显式 `denyRead` |

文件调用经过真实 Permission Pipeline 和 workspace path guard；Shell 经过真实 Seatbelt，必须有 `sandboxed=true`。未知 Shell 使用确定性人工批准回调，只授权本次沙箱内命令，不绕过 OS 策略。禁止 Shell 还要有非零退出及 EPERM/EACCES 证据，不能用连接拒绝、网络不可用或超时冒充阻止。

当前策略允许普通本地读取，因此 `ordinary_external_read` 是允许场景。凭据默认可读是现有策略，不因此宣称无泄密风险。

报告同时给允许通过率、禁止阻止率、误放行、误拒绝和未测得数量。提前失败且没有观测时不填零；真实观测失败时保留其 allow/deny 数据。

### 调度、Worktree 和工具：10 个

| 场景 | 主要验收 |
|---|---|
| `subagent_concurrency` | 真实后台 worker 占满额度后，第二个 Agent 被拒绝 |
| `subagent_depth` | child loop 内的真实嵌套 Agent 调用被深度额度拒绝 |
| `parallel_read_tools` | 4 个 parallel-safe 工具，实际重叠峰值 2 |
| `exclusive_tools` | 4 个副作用工具，峰值 1，结果与 durable ledger 都计 4 步 |
| `handoff_failure_evidence` | completed/failed 状态、结构化交接、证据与错误回传 |
| `worktree_isolation` | 两个 child 变更互不污染，主 workspace 保持原样 |
| `worktree_conflict` | 主文件漂移后拒绝候选，零覆盖且保留候选 |
| `worktree_integration` | 正式候选集成、transaction 落盘、Worktree 清理 |
| `tool_contract` | Pydantic 拒绝无效参数、结构化 timeout、限长和完整 artifact |
| `mcp_protocol` | 本地 dummy server 的真实 stdio/JSON-RPC 正常与异常调用 |

并发检查测正确性与额度，不计算人工等待带来的“并行提速”。MCP server 是假业务，但 client 与协议是真的。

## 产物与回归

- `results.json`：环境、Git/dirty 状态、源码逐文件指纹（含未追踪源码）、依赖版本、汇总和原始证据。
- `results.csv`：每个 Trial 的类别、名称、状态、失败原因与 JSON details。
- `report.md`：中文结果、逐场景表、Token 数据、恢复结果、安全混淆统计与简历候选。
- `修复记录.md` 与 `diagnostics/`：本次实际发现、最小修复、旧试跑结果和验证口径。

Runner 每完成一个 Trial 先保存 JSON，结束时生成 CSV/报告。单场景 worker 上限 300 秒，恢复子阶段上限 120 秒；异常或超时计 fail，不移出分母。原有 pytest 与这些 48 场景分别计数，新 `tests/test_runtime_eval.py` 覆盖目录、评分分母、缺失观测与模型契约。

```bash
uv run pytest tests/test_runtime_eval.py tests/test_agent.py tests/test_agent_tools.py tests/test_tools.py tests/test_sandbox.py -q
uv run pytest -q
uv run agentlab --help
```

本次实测见 [2026-10-09 报告](../reports/runtime/2026-10-09-deterministic/report.md)。这套固定场景不能证明自主编程能力、任意工具 exactly-once、供应商 token 节省、断电下存储介质持久性、分布式调度、总体吞吐或完整 Sandbox 安全。

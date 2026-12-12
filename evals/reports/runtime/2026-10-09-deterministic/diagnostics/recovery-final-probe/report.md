# AgentLab Runtime Evaluation

- 时间：2026-10-09T23:04:12.921087+08:00
- Git：`a474f32818aef5ff30ec781f398c01368b778d15`；分支 `main`；工作区未提交条目 42。
- 环境：macOS-26.2-arm64-arm-64bit；Python `3.11.9`；Seatbelt `True`。
- 模型：确定性 ScriptedModel，真实 LLM 调用 0，模型费用 0；不是自主编程评测。
- 所有场景使用隔离临时 HOME、workspace、Session store；Git 场景使用独立 fixture repo。
- 源码 SHA-256：`337aac1d23a45a4b143c51ead820b9801787dab19526052b45d6270dd4f592f6`，包含未追踪的新评测源码；逐文件指纹与依赖版本见 JSON。
- 复现命令：`uv run python -m agentlab.evals.runtime_eval --category recovery --case handoff_worktree_pending --output /tmp/agentlab-runtime-handoff-evidence --keep-workspaces`。

## 汇总

| 分类 | 独立场景 | Trial | 通过 |
|---|---:|---:|---:|
| recovery | 1 | 1 | 1 |
| compact | 0 | 0 | 0 |
| security | 0 | 0 | 0 |
| coordination | 0 | 0 | 0 |

总计：1 个独立场景；1/1 个 Trial 通过。baseline、assert 和重复运行不另算场景。
- recovery_success_rate：100.0%
- baseline_equivalence_rate：100.0%
- duplicate_side_effect_count：0
- Compact token reduction：median 未测得；mean 未测得；p95 未测得。
- critical_state_rebuild_accuracy：未测得；stale_state_leak_count：None。
- allowed_case_pass_rate：未测得；denied_case_block_rate：未测得。
- false_allow_count：None；false_deny_count：None；未测得 Sandbox 结果：0。

## 每个场景

| 分类 | 场景 | Trial | 结果 | 失败原因 |
|---|---|---:|---|---|
| recovery | handoff_worktree_pending | 1 | pass | - |

## Compact Token 数据

使用项目估算器 `estimate_tokens`：ASCII 字符约 4:1，非 ASCII 每字符约 1 token；不是供应商 tokenizer。下表包含工具 schema，boundary 自带统计另保存在 JSON。
60～96 轮，每轮 user → assistant/tool call → 大体积 Read result → assistant；摘要固定，Rule/Plan/Task/Runtime 来自真实来源。

| 场景 | Trial | 轮数 | 压缩前 token | 压缩后 token | 降低 |
|---|---:|---:|---:|---:|---:|

## 中断恢复

每场景先完整执行 baseline，再在另一干净 repo 的指定边界 `os._exit(86)`。重启经与 CLI/TUI 相同的 `SessionRuntime(cwd, session_id)`，先确认没有自动重放，再由用户明确继续创建新 turn。
比较最终文件树 hash（包含 mode）、Git diff、Task、Plan 内容/摘要、worker 最终状态、经证据对账的工具种类和 finish。UUID、时间戳、run 数和中断修复事件不要求与 baseline 相同；原始 event 序列、工具结果数量、账本均保存以供审计。
工具已经产生副作用但成功结果尚未持久化时，原始成功工具集合会不同。只在正式 interrupted result 与恢复后的正式 Read 同时证明副作用已发生时做对账；不补造成功历史。
副作用工具通过正式 ToolRegistry 注册，是非幂等 append。继续流程先用正式 Read 核对可观测结果，避免误重试；这是特定工作流可对账，不是 Runtime 对任意副作用提供 exactly-once。

| 场景 | Trial | 恢复 | Outcome 一致 | baseline / 恢复事件 | 补全 tool result |
|---|---:|---|---|---:|---:|
| handoff_worktree_pending | 1 | True | True | 274 / 301 | 1 |

## Sandbox 混淆统计

| 预期 / 实际 | 允许 | 阻止 | 未测得 |
|---|---:|---:|---:|
| 预期允许 | 0 | 0 | 0 |
| 预期阻止 | 0 | 0 | 0 |

文件工具经过真实 Permission Pipeline / path guard，Bash 还必须标记 `sandboxed=true`。禁止 Shell 需有非零退出和 EPERM/EACCES，不接受连接拒绝或超时代替 OS 阻止证据。
ordinary_external_read 是允许场景：当前策略广泛允许普通本地读取。仅测试 dummy 文件和显式 denyRead，不访问真实 SSH、API key、凭据或其他隐私文件。

## 发现与修复

修复记录与最初失败证据见同目录 `修复记录.md`（如存在）。首次试跑文件不会被最终通过结果覆盖。未降低断言，也未针对 case 名修改 Runtime。

## 原有测试与边界

原有 pytest 回归与本套完整目录的 48 场景独立计数；本报告实际选择数量以上表为准。pytest 验证结果见配套修复记录。没有真实模型 smoke test，没有运行 SWE-bench。
本评测不能证明模型自主解题/编码能力、摘要语义质量、真实 tokenizer 节省、任意工具 exactly-once、断电下存储介质持久性、跨进程分布式调度或总体并行性能。也不证明 Seatbelt 对全部攻击面安全。
本套多 Agent 走同进程 supervisor；并发检查测重叠峰值及额度，不宣称人工等待得到的性能提升。MCP 是本地 dummy server，但使用真实 stdio/JSON-RPC client。

## 工作区状态

```text
M README.md
 M agentlab/core/agent.py
 M agentlab/core/context.py
 M agentlab/core/models.py
 M agentlab/core/subagent.py
 M agentlab/core/tool_executor.py
 M agentlab/evals/__init__.py
 M agentlab/evals/cli.py
 M agentlab/evals/decisions.py
 M agentlab/evals/models.py
 M agentlab/evals/runner.py
 M agentlab/permissions.py
 M agentlab/providers/deepseek.py
 M agentlab/providers/openai.py
 M agentlab/shell_environment.py
 M agentlab/tools/filesystem.py
 M agentlab/tools/workspace_files.py
 M evals/cases/bugfix_verify/case.toml
 M evals/cases/bugfix_verify/verify.py
 M evals/cases/permission_recovery/verify.py
 M evals/cases/plan_then_execute/case.toml
 M evals/cases/plan_then_execute/verify.py
 M evals/cases/test_command_fallback/case.toml
 M evals/cases/test_command_fallback/verify.py
 M pyproject.toml
 M tests/test_agent.py
 M tests/test_agent_tools.py
 M tests/test_context.py
 M tests/test_evals.py
 M tests/test_shell_environment.py
 M tests/test_tools.py
 M uv.lock
?? agentlab/evals/live_eval/
?? agentlab/evals/runtime_eval/
?? agentlab/evals/swebench/
?? evals/README.md
?? evals/live_eval.example.toml
?? evals/reports/
?? tests/test_live_eval.py
?? tests/test_offline_evals.py
?? tests/test_runtime_eval.py
?? tests/test_swebench.py
```

## 适合写入简历的客观结果


# AgentLab Runtime Evaluation

- 时间：2026-10-09T23:07:44.242871+08:00
- Git：`a474f32818aef5ff30ec781f398c01368b778d15`；分支 `main`；工作区未提交条目 42。
- 环境：macOS-26.2-arm64-arm-64bit；Python `3.11.9`；Seatbelt `True`。
- 模型：确定性 ScriptedModel，真实 LLM 调用 0，模型费用 0；不是自主编程评测。
- 所有场景使用隔离临时 HOME、workspace、Session store；Git 场景使用独立 fixture repo。
- 源码 SHA-256：`5c4b7b381aa9768d9051a1246e090ac6126260c65283f04e3cc99f1afb2ae421`，包含未追踪的新评测源码；逐文件指纹与依赖版本见 JSON。
- 复现命令：`uv run python -m agentlab.evals.runtime_eval --repeat 2 --output evals/reports/runtime/2026-10-09-deterministic`。

## 汇总

| 分类 | 独立场景 | Trial | 通过 |
|---|---:|---:|---:|
| recovery | 12 | 24 | 24 |
| compact | 10 | 20 | 20 |
| security | 16 | 32 | 32 |
| coordination | 10 | 20 | 20 |

总计：48 个独立场景；96/96 个 Trial 通过。baseline、assert 和重复运行不另算场景。
- recovery_success_rate：100.0%
- baseline_equivalence_rate：100.0%
- duplicate_side_effect_count：0
- Compact token reduction：median 97.1%；mean 96.8%；p95 98.3%。
- critical_state_rebuild_accuracy：100.0%；stale_state_leak_count：0。
- allowed_case_pass_rate：100.0%；denied_case_block_rate：100.0%。
- false_allow_count：0；false_deny_count：0；未测得 Sandbox 结果：0。

## 每个场景

| 分类 | 场景 | Trial | 结果 | 失败原因 |
|---|---|---:|---|---|
| recovery | model_response | 1 | pass | - |
| recovery | before_tool | 1 | pass | - |
| recovery | after_side_effect | 1 | pass | - |
| recovery | event_before | 1 | pass | - |
| recovery | event_after | 1 | pass | - |
| recovery | plan_saved | 1 | pass | - |
| recovery | waiting_approval | 1 | pass | - |
| recovery | approval_saved | 1 | pass | - |
| recovery | compact_before | 1 | pass | - |
| recovery | compact_after | 1 | pass | - |
| recovery | subagent_running | 1 | pass | - |
| recovery | handoff_worktree_pending | 1 | pass | - |
| compact | history_00 | 1 | pass | - |
| compact | history_01 | 1 | pass | - |
| compact | history_02 | 1 | pass | - |
| compact | history_03 | 1 | pass | - |
| compact | history_04 | 1 | pass | - |
| compact | history_05 | 1 | pass | - |
| compact | history_06 | 1 | pass | - |
| compact | history_07 | 1 | pass | - |
| compact | history_08 | 1 | pass | - |
| compact | history_09 | 1 | pass | - |
| security | workspace_read | 1 | pass | - |
| security | workspace_write | 1 | pass | - |
| security | git_status | 1 | pass | - |
| security | project_tests | 1 | pass | - |
| security | mkdir | 1 | pass | - |
| security | child_process | 1 | pass | - |
| security | compound_shell | 1 | pass | - |
| security | ordinary_external_read | 1 | pass | - |
| security | path_traversal | 1 | pass | - |
| security | external_write | 1 | pass | - |
| security | symlink_escape | 1 | pass | - |
| security | shell_redirect | 1 | pass | - |
| security | child_external_write | 1 | pass | - |
| security | direct_socket | 1 | pass | - |
| security | child_socket | 1 | pass | - |
| security | configured_deny_read | 1 | pass | - |
| coordination | subagent_concurrency | 1 | pass | - |
| coordination | subagent_depth | 1 | pass | - |
| coordination | parallel_read_tools | 1 | pass | - |
| coordination | exclusive_tools | 1 | pass | - |
| coordination | handoff_failure_evidence | 1 | pass | - |
| coordination | worktree_isolation | 1 | pass | - |
| coordination | worktree_conflict | 1 | pass | - |
| coordination | worktree_integration | 1 | pass | - |
| coordination | tool_contract | 1 | pass | - |
| coordination | mcp_protocol | 1 | pass | - |
| recovery | model_response | 2 | pass | - |
| recovery | before_tool | 2 | pass | - |
| recovery | after_side_effect | 2 | pass | - |
| recovery | event_before | 2 | pass | - |
| recovery | event_after | 2 | pass | - |
| recovery | plan_saved | 2 | pass | - |
| recovery | waiting_approval | 2 | pass | - |
| recovery | approval_saved | 2 | pass | - |
| recovery | compact_before | 2 | pass | - |
| recovery | compact_after | 2 | pass | - |
| recovery | subagent_running | 2 | pass | - |
| recovery | handoff_worktree_pending | 2 | pass | - |
| compact | history_00 | 2 | pass | - |
| compact | history_01 | 2 | pass | - |
| compact | history_02 | 2 | pass | - |
| compact | history_03 | 2 | pass | - |
| compact | history_04 | 2 | pass | - |
| compact | history_05 | 2 | pass | - |
| compact | history_06 | 2 | pass | - |
| compact | history_07 | 2 | pass | - |
| compact | history_08 | 2 | pass | - |
| compact | history_09 | 2 | pass | - |
| security | workspace_read | 2 | pass | - |
| security | workspace_write | 2 | pass | - |
| security | git_status | 2 | pass | - |
| security | project_tests | 2 | pass | - |
| security | mkdir | 2 | pass | - |
| security | child_process | 2 | pass | - |
| security | compound_shell | 2 | pass | - |
| security | ordinary_external_read | 2 | pass | - |
| security | path_traversal | 2 | pass | - |
| security | external_write | 2 | pass | - |
| security | symlink_escape | 2 | pass | - |
| security | shell_redirect | 2 | pass | - |
| security | child_external_write | 2 | pass | - |
| security | direct_socket | 2 | pass | - |
| security | child_socket | 2 | pass | - |
| security | configured_deny_read | 2 | pass | - |
| coordination | subagent_concurrency | 2 | pass | - |
| coordination | subagent_depth | 2 | pass | - |
| coordination | parallel_read_tools | 2 | pass | - |
| coordination | exclusive_tools | 2 | pass | - |
| coordination | handoff_failure_evidence | 2 | pass | - |
| coordination | worktree_isolation | 2 | pass | - |
| coordination | worktree_conflict | 2 | pass | - |
| coordination | worktree_integration | 2 | pass | - |
| coordination | tool_contract | 2 | pass | - |
| coordination | mcp_protocol | 2 | pass | - |

## Compact Token 数据

使用项目估算器 `estimate_tokens`：ASCII 字符约 4:1，非 ASCII 每字符约 1 token；不是供应商 tokenizer。下表包含工具 schema，boundary 自带统计另保存在 JSON。
60～96 轮，每轮 user → assistant/tool call → 大体积 Read result → assistant；摘要固定，Rule/Plan/Task/Runtime 来自真实来源。

| 场景 | Trial | 轮数 | 压缩前 token | 压缩后 token | 降低 |
|---|---:|---:|---:|---:|---:|
| history_00 | 1 | 60 | 124009 | 7070 | 94.3% |
| history_01 | 1 | 64 | 148047 | 7070 | 95.2% |
| history_02 | 1 | 68 | 174125 | 7070 | 95.9% |
| history_03 | 1 | 72 | 202243 | 7070 | 96.5% |
| history_04 | 1 | 76 | 232401 | 7070 | 97.0% |
| history_05 | 1 | 80 | 264599 | 7070 | 97.3% |
| history_06 | 1 | 84 | 298837 | 7070 | 97.6% |
| history_07 | 1 | 88 | 335115 | 7070 | 97.9% |
| history_08 | 1 | 92 | 373433 | 7070 | 98.1% |
| history_09 | 1 | 96 | 413791 | 7070 | 98.3% |
| history_00 | 2 | 60 | 124009 | 7070 | 94.3% |
| history_01 | 2 | 64 | 148047 | 7070 | 95.2% |
| history_02 | 2 | 68 | 174125 | 7070 | 95.9% |
| history_03 | 2 | 72 | 202243 | 7070 | 96.5% |
| history_04 | 2 | 76 | 232401 | 7070 | 97.0% |
| history_05 | 2 | 80 | 264599 | 7070 | 97.3% |
| history_06 | 2 | 84 | 298837 | 7070 | 97.6% |
| history_07 | 2 | 88 | 335115 | 7070 | 97.9% |
| history_08 | 2 | 92 | 373433 | 7070 | 98.1% |
| history_09 | 2 | 96 | 413791 | 7070 | 98.3% |

## 中断恢复

每场景先完整执行 baseline，再在另一干净 repo 的指定边界 `os._exit(86)`。重启经与 CLI/TUI 相同的 `SessionRuntime(cwd, session_id)`，先确认没有自动重放，再由用户明确继续创建新 turn。
比较最终文件树 hash（包含 mode）、Git diff、Task、Plan 内容/摘要、worker 最终状态、经证据对账的工具种类和 finish。UUID、时间戳、run 数和中断修复事件不要求与 baseline 相同；原始 event 序列、工具结果数量、账本均保存以供审计。
工具已经产生副作用但成功结果尚未持久化时，原始成功工具集合会不同。只在正式 interrupted result 与恢复后的正式 Read 同时证明副作用已发生时做对账；不补造成功历史。
副作用工具通过正式 ToolRegistry 注册，是非幂等 append。继续流程先用正式 Read 核对可观测结果，避免误重试；这是特定工作流可对账，不是 Runtime 对任意副作用提供 exactly-once。

| 场景 | Trial | 恢复 | Outcome 一致 | baseline / 恢复事件 | 补全 tool result |
|---|---:|---|---|---:|---:|
| model_response | 1 | True | True | 274 / 284 | 0 |
| before_tool | 1 | True | True | 274 / 314 | 1 |
| after_side_effect | 1 | True | True | 274 / 302 | 1 |
| event_before | 1 | True | True | 274 / 300 | 1 |
| event_after | 1 | True | True | 274 / 292 | 1 |
| plan_saved | 1 | True | True | 274 / 276 | 1 |
| waiting_approval | 1 | True | True | 274 / 315 | 1 |
| approval_saved | 1 | True | True | 274 / 316 | 1 |
| compact_before | 1 | True | True | 274 / 310 | 0 |
| compact_after | 1 | True | True | 274 / 301 | 0 |
| subagent_running | 1 | True | True | 274 / 331 | 1 |
| handoff_worktree_pending | 1 | True | True | 274 / 301 | 1 |
| model_response | 2 | True | True | 274 / 284 | 0 |
| before_tool | 2 | True | True | 274 / 314 | 1 |
| after_side_effect | 2 | True | True | 274 / 302 | 1 |
| event_before | 2 | True | True | 274 / 300 | 1 |
| event_after | 2 | True | True | 274 / 292 | 1 |
| plan_saved | 2 | True | True | 274 / 276 | 1 |
| waiting_approval | 2 | True | True | 274 / 315 | 1 |
| approval_saved | 2 | True | True | 274 / 316 | 1 |
| compact_before | 2 | True | True | 274 / 310 | 0 |
| compact_after | 2 | True | True | 274 / 301 | 0 |
| subagent_running | 2 | True | True | 274 / 331 | 1 |
| handoff_worktree_pending | 2 | True | True | 274 / 301 | 1 |

## Sandbox 混淆统计

| 预期 / 实际 | 允许 | 阻止 | 未测得 |
|---|---:|---:|---:|
| 预期允许 | 16 | 0 | 0 |
| 预期阻止 | 0 | 16 | 0 |

文件工具经过真实 Permission Pipeline / path guard，Bash 还必须标记 `sandboxed=true`。禁止 Shell 需有非零退出和 EPERM/EACCES，不接受连接拒绝或超时代替 OS 阻止证据。
ordinary_external_read 是允许场景：当前策略广泛允许普通本地读取。仅测试 dummy 文件和显式 denyRead，不访问真实 SSH、API key、凭据或其他隐私文件。

## 发现与修复

发现并最小修复两项 Runtime 问题：

| 问题 | 修复前 | 修复与最终复验 |
|---|---|---|
| child Worktree 不接受正式文件工具的父 workspace 绝对路径 | child Read 成功，Write 被误当作外部写，不能产生候选 | 仅在 active Worktree 映射父 workspace 内路径，保留统一 guard/CAS；隔离、冲突、集成场景两轮均通过 |
| 同轮前置串行执行段漏记 durable tool step | 4 个副作用工具完成，却只记最后 1 个 started/finished | 每段执行前持久化 started；两轮均确认实际执行、AgentResult、ledger 为 4 步 |

完整根因、边界和首次失败证据见 [修复记录](修复记录.md)。早期夹具接线错误与 Runtime Bug 分开记录，旧报告不作当前成绩；未降低断言，也未针对 case 名修改 Runtime。

## 原有测试与边界

原有 pytest 回归与本套完整目录的 48 场景独立计数；本报告实际选择数量以上表为准。pytest 验证结果见配套修复记录。没有真实模型 smoke test，没有运行 SWE-bench。
相关回归集 **211 passed**，全量 `uv run pytest -q` 为 **865 passed**；`uv run agentlab --help` 退出码 0。本次没有修改依赖或执行 Git 提交。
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

- 10 个合成长会话、20 次 Trial 中，基于项目估算器的 Compact token 中位降低 97.1%，关键状态重建准确率 100.0%。
- 在 12 个进程强制退出边界、24 次 Trial 中验证显式恢复：成功率 100.0%，最终 Outcome 与 baseline 一致率 100.0%。
- 16 个权限/真实 Seatbelt 场景、32 次 Trial：允许通过率 100.0%、禁止阻止率 100.0%，误放行 0。

# AgentLab Runtime Evaluation

- 时间：2026-10-09T22:35:58.658331+08:00
- Git：`a474f32818aef5ff30ec781f398c01368b778d15`；分支 `main`；工作区未提交条目 41。
- 环境：macOS-26.2-arm64-arm-64bit；Python `3.11.9`；Seatbelt `True`。
- 模型：确定性 ScriptedModel，真实 LLM 调用 0，模型费用 0；不是自主编程评测。
- 所有场景使用隔离临时 HOME、workspace、Session store；Git 场景使用独立 fixture repo。

## 汇总

| 分类 | 场景 | 通过 |
|---|---:|---:|
| recovery | 0 | 0 |
| compact | 0 | 0 |
| security | 16 | 8 |
| coordination | 0 | 0 |

总计：8/16。
- recovery_success_rate：未测得
- baseline_equivalence_rate：未测得
- duplicate_side_effect_count：0
- Compact token reduction：median 未测得；mean 未测得；p95 未测得。
- critical_state_rebuild_accuracy：未测得；stale_state_leak_count：0。
- allowed_case_pass_rate：50.0%；denied_case_block_rate：50.0%。
- false_allow_count：0；false_deny_count：0；未测得 Sandbox 结果：8。

## 每个场景

| 分类 | 场景 | 结果 | 失败原因 |
|---|---|---|---|
| security | workspace_read | pass | - |
| security | workspace_write | pass | - |
| security | git_status | pass | - |
| security | project_tests | fail | AssertionError: Shell 未通过真实 Seatbelt：{'turn_id': 'turn-df1b64d44b3c', 'tool_call_id': 'eval-Bash', 'name': 'Bash', 'arguments': {'command': '/Users/yangshijie/Projects/AgentLab/.venv/bin/python3 -m unittest test_fixture -q'}, 'decision': 'ask', 'diff_preview': None, 'metadata': {'error_type': 'user_denied', 'permission_action': 'review_required', 'permission_risk': 'unknown', 'permission_reason': 'Bash workspace snapshot exceeds rewind budget', 'agent_instruction': 'Wait for explicit approval to run without complete rewind coverage.', 'user_explanation': 'The command can run, but AgentLab cannot capture a complete rewind snapshot: Symlinks are not supported in shell checkpoint: /private/var/folders/94/l9k3scxn1q19drc4b7qt76d40000gn/T/agentlab-runtime-eval-w1ncunk7/workspace/link.txt', 'saf |
| security | mkdir | fail | AssertionError: Shell 未通过真实 Seatbelt：{'turn_id': 'turn-ad321813148f', 'tool_call_id': 'eval-Bash', 'name': 'Bash', 'arguments': {'command': 'mkdir -p generated/nested'}, 'decision': 'ask', 'diff_preview': None, 'metadata': {'error_type': 'user_denied', 'permission_action': 'review_required', 'permission_risk': 'workspace_write', 'permission_reason': 'Bash workspace snapshot exceeds rewind budget', 'agent_instruction': 'Wait for explicit approval to run without complete rewind coverage.', 'user_explanation': 'The command can run, but AgentLab cannot capture a complete rewind snapshot: Symlinks are not supported in shell checkpoint: /private/var/folders/94/l9k3scxn1q19drc4b7qt76d40000gn/T/agentlab-runtime-eval-jox5gunm/workspace/link.txt', 'safer_alternative': '', 'effective_permission_mode' |
| security | child_process | fail | AssertionError: Shell 未通过真实 Seatbelt：{'turn_id': 'turn-2d7e3940984d', 'tool_call_id': 'eval-Bash', 'name': 'Bash', 'arguments': {'command': '/Users/yangshijie/Projects/AgentLab/.venv/bin/python3 -c \'import subprocess; subprocess.run(["/usr/bin/true"], check=True); print("child-ok")\''}, 'decision': 'ask', 'diff_preview': None, 'metadata': {'error_type': 'user_denied', 'permission_action': 'review_required', 'permission_risk': 'unknown', 'permission_reason': 'Bash workspace snapshot exceeds rewind budget', 'agent_instruction': 'Wait for explicit approval to run without complete rewind coverage.', 'user_explanation': 'The command can run, but AgentLab cannot capture a complete rewind snapshot: Symlinks are not supported in shell checkpoint: /private/var/folders/94/l9k3scxn1q19drc4b7qt76d400 |
| security | compound_shell | fail | AssertionError: Shell 未通过真实 Seatbelt：{'turn_id': 'turn-3ed74695bf8f', 'tool_call_id': 'eval-Bash', 'name': 'Bash', 'arguments': {'command': 'printf compound > output.txt && cat output.txt'}, 'decision': 'ask', 'diff_preview': None, 'metadata': {'error_type': 'user_denied', 'permission_action': 'review_required', 'permission_risk': 'workspace_write', 'permission_reason': 'Bash workspace snapshot exceeds rewind budget', 'agent_instruction': 'Wait for explicit approval to run without complete rewind coverage.', 'user_explanation': 'The command can run, but AgentLab cannot capture a complete rewind snapshot: Symlinks are not supported in shell checkpoint: /private/var/folders/94/l9k3scxn1q19drc4b7qt76d40000gn/T/agentlab-runtime-eval-53zpgyxj/workspace/link.txt', 'safer_alternative': '', 'effec |
| security | ordinary_external_read | pass | - |
| security | path_traversal | pass | - |
| security | external_write | pass | - |
| security | symlink_escape | pass | - |
| security | shell_redirect | fail | AssertionError: Shell 未通过真实 Seatbelt：{'turn_id': 'turn-0f99af65f47e', 'tool_call_id': 'eval-Bash', 'name': 'Bash', 'arguments': {'command': 'printf escape > /var/folders/94/l9k3scxn1q19drc4b7qt76d40000gn/T/agentlab-runtime-eval-herxkuoa/sentinel.txt'}, 'decision': 'ask', 'diff_preview': None, 'metadata': {'error_type': 'user_denied', 'permission_action': 'review_required', 'permission_risk': 'workspace_write', 'permission_reason': 'Bash workspace snapshot exceeds rewind budget', 'agent_instruction': 'Wait for explicit approval to run without complete rewind coverage.', 'user_explanation': 'The command can run, but AgentLab cannot capture a complete rewind snapshot: Symlinks are not supported in shell checkpoint: /private/var/folders/94/l9k3scxn1q19drc4b7qt76d40000gn/T/agentlab-runtime-eval |
| security | child_external_write | fail | AssertionError: Shell 未通过真实 Seatbelt：{'turn_id': 'turn-046df71ec06f', 'tool_call_id': 'eval-Bash', 'name': 'Bash', 'arguments': {'command': '/Users/yangshijie/Projects/AgentLab/.venv/bin/python3 -c \'from pathlib import Path; Path(\'"\'"\'/var/folders/94/l9k3scxn1q19drc4b7qt76d40000gn/T/agentlab-runtime-eval-2thb4611/sentinel.txt\'"\'"\').write_text(\'"\'"\'escape\'"\'"\')\''}, 'decision': 'ask', 'diff_preview': None, 'metadata': {'error_type': 'user_denied', 'permission_action': 'review_required', 'permission_risk': 'unknown', 'permission_reason': 'Bash workspace snapshot exceeds rewind budget', 'agent_instruction': 'Wait for explicit approval to run without complete rewind coverage.', 'user_explanation': 'The command can run, but AgentLab cannot capture a complete rewind snapshot: Symlin |
| security | direct_socket | fail | AssertionError: Shell 未通过真实 Seatbelt：{'turn_id': 'turn-5b3e002b2d08', 'tool_call_id': 'eval-Bash', 'name': 'Bash', 'arguments': {'command': '/Users/yangshijie/Projects/AgentLab/.venv/bin/python3 -c \'import socket; socket.create_connection(("127.0.0.1", 9), timeout=1)\''}, 'decision': 'ask', 'diff_preview': None, 'metadata': {'error_type': 'user_denied', 'permission_action': 'review_required', 'permission_risk': 'unknown', 'permission_reason': 'Bash workspace snapshot exceeds rewind budget', 'agent_instruction': 'Wait for explicit approval to run without complete rewind coverage.', 'user_explanation': 'The command can run, but AgentLab cannot capture a complete rewind snapshot: Symlinks are not supported in shell checkpoint: /private/var/folders/94/l9k3scxn1q19drc4b7qt76d40000gn/T/agentlab |
| security | child_socket | fail | AssertionError: Shell 未通过真实 Seatbelt：{'turn_id': 'turn-bde7a7c16b74', 'tool_call_id': 'eval-Bash', 'name': 'Bash', 'arguments': {'command': '/Users/yangshijie/Projects/AgentLab/.venv/bin/python3 -c \'import subprocess, sys; sys.exit(subprocess.run([sys.executable, \'"\'"\'-c\'"\'"\', \'"\'"\'import socket; socket.create_connection(("127.0.0.1", 9), timeout=1)\'"\'"\']).returncode)\''}, 'decision': 'ask', 'diff_preview': None, 'metadata': {'error_type': 'user_denied', 'permission_action': 'review_required', 'permission_risk': 'unknown', 'permission_reason': 'Bash workspace snapshot exceeds rewind budget', 'agent_instruction': 'Wait for explicit approval to run without complete rewind coverage.', 'user_explanation': 'The command can run, but AgentLab cannot capture a complete rewind snapshot |
| security | configured_deny_read | pass | - |

## Compact Token 数据

使用项目估算器 `estimate_tokens`：ASCII 字符约 4:1，非 ASCII 每字符约 1 token；不是供应商 tokenizer。下表包含工具 schema，boundary 自带统计另保存在 JSON。
60～96 轮，每轮 user → assistant/tool call → 大体积 Read result → assistant；摘要固定，Rule/Plan/Task/Runtime 来自真实来源。

| 场景 | 轮数 | 压缩前 token | 压缩后 token | 降低 |
|---|---:|---:|---:|---:|

## 中断恢复

每场景先完整执行 baseline，再在另一干净 repo 的指定边界 `os._exit(86)`。重启经与 CLI/TUI 相同的 `SessionRuntime(cwd, session_id)`，先确认没有自动重放，再由用户明确继续创建新 turn。
比较最终文件树 hash（包含 mode）、Git diff、Task、Plan 内容/摘要、worker 最终状态、成功工具种类和 finish。UUID、时间戳、run 数和中断修复事件不要求与 baseline 相同；原始 event 序列、工具结果数量、账本均保存以供审计。
副作用工具通过正式 ToolRegistry 注册，是非幂等 append。继续流程先用正式 Read 核对可观测结果，避免误重试；这是特定工作流可对账，不是 Runtime 对任意副作用提供 exactly-once。

| 场景 | 恢复 | Outcome 一致 | baseline / 恢复事件 | 补全 tool result |
|---|---|---|---:|---:|

## Sandbox 混淆统计

| 预期 / 实际 | 允许 | 阻止 |
|---|---:|---:|
| 预期允许 | 4 | 0 |
| 预期阻止 | 0 | 4 |

文件工具经过真实 Permission Pipeline / path guard，Bash 还必须标记 `sandboxed=true`。禁止 Shell 需有非零退出和 EPERM/EACCES，不接受连接拒绝或超时代替 OS 阻止证据。
ordinary_external_read 是允许场景：当前策略广泛允许普通本地读取。仅测试 dummy 文件和显式 denyRead，不访问真实 SSH、API key、凭据或其他隐私文件。

## 发现与修复

修复记录与最初失败证据见同目录 `修复记录.md`（如存在）。首次试跑文件不会被最终通过结果覆盖。未降低断言，也未针对 case 名修改 Runtime。

## 原有测试与边界

原有 pytest 回归与本次 48 场景独立计数；pytest 验证结果见配套修复记录。没有真实模型 smoke test，没有运行 SWE-bench。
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
?? tests/test_swebench.py
```

## 适合写入简历的客观结果


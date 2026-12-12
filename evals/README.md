# 评测状态说明

## 当前状态

2026-10-09 将自建场景 Harness、对应离线场景和 `live_eval` 标记为 **legacy（历史实验）**。常规 `pytest` 回归继续维护；SWE-bench 独立保留，不受此次状态调整影响。

| 内容 | 状态 | 说明 |
|---|---|---|
| 常规模块、集成和 TUI 回归 | 继续维护 | 用于检查代码行为与边界 |
| `agentlab.evals.runtime_eval` | Runtime 确定性评测 | 48 场景，替换模型响应但保留正式 Runtime 与真实 Seatbelt；不是自主编码成绩 |
| `agentlab-eval swebench` | 保持现状 | 不迁移实现，不调整运行、恢复或评分行为 |
| `evals/cases/` 与自建 Harness | legacy | 9 个自建任务；`agentlab-eval list/run/report` 保留供历史复现 |
| `tests/test_offline_evals.py` | legacy 场景回归 | 预写模型响应，只检查执行契约与评分器 |
| `agentlab/evals/live_eval/` | legacy | 5 个真实模型小任务；`agentlab-live-eval` 保留供历史复现 |
| `evals/live_eval.example.toml` | legacy | 历史配置示例，不是推荐运行配置 |
| `evals/reports/` 中的两份 2026-10-09 自建评测报告 | legacy | 保留当时结果和排错过程，不作为当前能力成绩 |

## 为什么归入 Legacy

自建题规模小、代表性不足，部分检查只证明来源标签、事件或特定工具路径存在，没有充分检验回答质量、压缩质量或真实任务完成能力。离线响应本身包含解题步骤；真实模型实验主要是少量单次作答，尚未建立稳定的能力统计。

这些实验仍有排障和回归价值，但不应继续包装成正式能力评测。后续若建设新的评测体系，应重新明确任务分布、独立验收与重复试验方法，而不是直接沿用旧通过率。

## 保留边界

- 不删除或迁移代码、题库、命令入口和本地原始产物，不修改历史数值。
- `tests/test_evals.py`、`tests/test_offline_evals.py`、`tests/test_live_eval.py` 继续由默认 `pytest` 收集，作为保留代码的回归检查；不会因此发起付费模型调用。
- 不把 legacy 场景的通过数当作模型或 Agent 的能力成绩，也不作为当前推荐的发布前能力评测。
- 不调整共用模块的导入路径或运行逻辑，避免影响独立的 SWE-bench 自动化。

历史设计说明保留在 `notes/08-平台与扩展/03-评测Harness设计.md`、`notes/08-平台与扩展/05-最小真实模型端到端评测.md`，两篇笔记均已标注 legacy。

## 当前 Runtime 评测

```bash
uv run python -m agentlab.evals.runtime_eval --repeat 2 --output evals/reports/runtime/latest
```

它与历史自建解题任务目的不同：预设响应只提供确定性驱动，检查恢复、Compact 状态重建、权限与真实 OS 拒绝、调度和隔离等工程性质。每次运行重新建立干净夹具，不利用真实用户 Session 或凭据；不能把通过率写成模型自主解题成功率。

场景、验收与局限见 [运行说明](runtime/README.md)，实测产物见 [2026-10-09 报告](reports/runtime/2026-10-09-deterministic/report.md)。JSON/CSV 保留失败样本和重复 Trial；旧试跑中统计口径的问题单独归档，不参与最终成绩。

# 执行层评测

下列命令在仓库根目录执行。历史分数仅描述对应版本的单会话能力。跨 Bot 协作尚未进入评测阶段。

## Runtime 确定性评测

这套评测只替换 `LLMProvider` 的模型响应，实际经过 `CodingAgent`、`SessionRuntime`、Context Builder、权限、真实 macOS Seatbelt、子代理与工具执行链路。验证 Runtime 的工程行为，不评估模型自主编码能力，与 legacy 小任务及 SWE-bench 分开计数。

```bash
# 48 个场景，各运行两轮；不调用真实模型，不产生模型费用
uv run python -m agentlab.evals.runtime_eval --repeat 2 --output evals/reports/runtime/latest
```

覆盖 12 个进程强制退出/显式恢复、10 个合成长会话 Compact、16 个允许/禁止边界、10 个调度/Worktree/工具/MCP 场景。每个 Trial 使用隔离 HOME、Session store 与临时 workspace；Shell 必须由真实 Seatbelt 执行，环境不支持时明确失败，不以 mock 或 skip 代替。

产出 JSON、CSV 和中文 Markdown 报告。恢复比较最终文件、Git diff、Task、Plan、Runtime、交接证据与 finish；不要求中断历史逐字一致，也不声称任意副作用 exactly-once。Compact 统计实际模型请求（包括工具 schema）的项目估算 token，固定摘要不证明真实模型的语义压缩质量。

运行说明与场景目录见 [Runtime 评测说明](../evals/runtime/README.md)。本次实测与修复记录见 [2026-10-09 Runtime 报告](../evals/reports/runtime/2026-10-09-deterministic/report.md)。

## Legacy 自建评测

自 2026-10-09 起，以下自建评测标记为 **legacy（历史实验）**，不再推荐作为当前能力评测入口，也不将其通过率用于项目能力或稳定性结论。

| 历史实现 | 范围 | 保留用途 |
|---|---|---|
| 自建场景 Harness | `evals/cases/` 的 9 个任务，`agentlab-eval list/run/report`，对应离线脚本场景 | 复盘执行链路、权限与评分器问题 |
| `live_eval` | 5 个标准库 Python 小任务，`agentlab-live-eval` | 复盘早期真实模型、Plan 和子代理链路 |

原因是题目规模和代表性有限，部分验收偏重结构标记或预设路径；离线响应包含解题步骤，真实模型少量单次作答也不足以支持稳定能力结论。保留代码、入口和历史结果，便于复现与查阅，不继续作为正式评测体系扩展。

常规 `pytest` 回归继续维护；`tests/test_evals.py`、`tests/test_offline_evals.py`、`tests/test_live_eval.py` 仍留在默认测试集中，作为保留代码的回归检查，不作为能力成绩。SWE-bench 及其自动化运行不属于本次 legacy 范围，入口与行为不变。

归档范围见 [评测状态说明](../evals/README.md)。历史记录见 [离线实验报告](../evals/reports/2026-10-09-offline.md)、[真实模型实验报告](../evals/reports/2026-10-09-live-eval.md)；对应设计笔记保留为 legacy 参考。

## SWE-bench Lite 开发集评测

已接入官方 Lite **dev 开发集的 23 题**：在每题独立 Docker 环境中运行 AgentLab，导出补丁，再在全新容器中使用官方测试评分。固定数据 revision 和 `swebench==4.1.0`；这是开发集评测，不是 Lite 300 题测试集成绩。

正式模型使用 DeepSeek-V4.1-Flash（`deepseek-flash`）。解题容器以非 root 用户运行，使用 `container` 沙箱后端和正常 `accept_edits` 权限，开放 Plan、任务追踪、Subagent/Worktree 并启用 Verification。Docker 内部网络阻止公网访问，独立转发器只接受固定模型的推理请求；评分数据与 Docker socket 不挂入解题容器。日常 macOS 默认沙箱仍为 Seatbelt。

需要可用的 Docker 和 Buildx。默认串行运行 x86_64 镜像，ARM Mac 使用模拟，首次下载和构建会比较慢；完整镜像需要额外的磁盘空间。空间紧张时按题串行准备，避免多个 Runtime 版本的任务镜像和并行预热挤满磁盘；可回收已结束且无容器引用的本次任务叠加镜像和构建缓存，保留冻结 Runtime、目标依赖基线与所有评测记录。

```bash
# 安装评测依赖、检查 Docker、下载固定版本的 23 题；均不调用模型
uv sync --extra dev --extra swebench
uv run --extra swebench agentlab-eval swebench doctor
uv run --extra swebench agentlab-eval swebench prepare

# 先验证一题的 Docker、工具和目标 Python；不调用模型
uv run --extra swebench agentlab-eval swebench prepare --images --check \
  --instance-id marshmallow-code__marshmallow-1359

# 空间充足后提前准备全部题目的镜像；不调用模型
uv run --extra swebench agentlab-eval swebench prepare --images --check

# 配好 DeepSeek 凭据后，在你选定的低价时段一键启动全部 23 题
uv run --extra swebench agentlab-eval swebench run
```

默认模型为 `deepseek-flash`，推理强度为 `high`。读取 `/providers` 已保存的凭据或 `DEEPSEEK_API_KEY`，不会把 key 写入运行配置。每题默认限制 60 次主模型调用、200 次工具步骤、累计 100 万总 token、6 万输出 token，Agent 超时 20 分钟、官方测试超时 30 分钟。累计 token 预算在请求返回后检查，可能超过一个请求的用量，**不能当作严格费用封顶**。完整串行运行也可能跨过低价时段；程序不会自动等待、定时启动或调整供应商价格。

```bash
# 先跑一题真实模型评测；这条命令会产生模型费用
uv run --extra swebench agentlab-eval swebench run --limit 1

# 继续同一场运行，已完成作答不重复调用模型
uv run --extra swebench agentlab-eval swebench resume <RUN_ID>

# 只重跑已有补丁的评分；不调用模型
uv run --extra swebench agentlab-eval swebench grade <RUN_ID>

# 查看最新报告；不需要 Docker 和 API key
uv run --extra swebench agentlab-eval swebench report
```

如果某题上次作答中断或报错，默认恢复会保留已有补丁和记录；需要再次调用模型时显式使用 `resume <RUN_ID> --retry-errors`。已经通过的题目不会重做，未通过官方测试的正常作答也不会自动重做。

结果保存在 `.agentlab/evals/swebench/runs/<RUN_ID>/`：`report.md`、`report.json`、`results.json`、`results.csv`、标准格式 `predictions.jsonl`，以及每题的补丁、transcript、用量、耗时和评分日志。失败、超时、空补丁都保留在分母中。可在 `run` 上提供 `--input-price`、`--cache-price`、`--output-price`，单位为所选 `--currency`（默认 USD，可选 CNY）/百万 token；输入和输出单价必须一起提供。未填单价时只记录用量，不假装知道账单；断线可能产生已计费但未返回用量的请求。

需要控制真实费用时，同时提供 `--max-cost`（每题每次）和 `--max-run-cost`（整场含重试），并填写 `--price-source`。封顶模式在每个请求前保守预留费用，`--request-max-output-tokens` 默认 8192；SDK 自动重试和流式失败补调关闭。用量未知仍不记零：有可信保守费用上界且额度充足时，可继续其他未执行题目；缺少上界则停止，失败题不自动重做。预算耗尽仍会评分已有补丁；新建 run 不代表用户总预算重新获得一份额度。

独立模型转发器只在发送任何 HTTP 请求之前有限重试临时 DNS 解析错误，已发送请求不补调。转发器单独冻结源码和镜像，便于修复传输故障而保留既有作答 Runtime；每次记录其镜像 ID，最终轮同时冻结两者。

初次全量运行可加 `--max-new-attempts 1 --stop-on-failure`，每次只新增一道作答，检查结果后再 resume；环境、评分或作答失败时先排查。作答容器只保留当前 Git checkout 的深度一快照，后续提交、标签和远端历史不对模型开放，避免从镜像中的未来修复获取答案。

容器只挂载该题的精简请求和独立输出目录；参考答案与隐藏测试仅在宿主评分端保存。评测保留正式文件、Shell、Plan、任务追踪、Subagent/Worktree 工具，关闭 Web、MCP 和询问用户，启用 Verification。宿主按预先授权的本地范围处理 Plan 和候选应用审批。解题容器没有公网出口，只能通过独立转发器访问固定模型推理接口。Agent 是否实际使用计划、压缩和子代理，由其自主决定，行为数据会记录。

本地重建需要可编辑安装的历史 Python 项目时，适配器使用独立兼容镜像标签，并在目标环境中固定 `pip<25`，避免新版 pip 移除旧安装接口导致构建失败；不修改项目代码或官方测试。已缓存的官方镜像仍优先复用，逐题镜像元数据会说明是否使用了兼容路径。

历史镜像的浮动依赖也可能使测试无法启动。适配器检查已有 Python 依赖：NumPy 2.x 约束为 `numpy<2`，pytest 8.x 约束为 `pytest<8`（保留旧测试初始化协议）；已装 VTK 但缺少 OpenGL 动态库时补齐系统库。均使用独立兼容镜像，并保留 pip 约束，避免评分前重新安装项目时又升级。解题和评分使用相同的目标依赖基线，官方源码、测试脚本和判定规则不变；镜像元数据保留原始镜像 ID 与兼容策略。环境故障必须修复后重新运行或重新评分，不能当作代码修复失败；正常未通过的补丁不因此获得重试。

本次真实 DeepSeek-V4.1-Flash 开发集评测已取得全部23题有效判定：**16/23（69.6%）成功、7题失败、基础设施错误0题**。这是诊断轮修复基础设施后的汇总；按用户修正目标补齐后停止，未启动独立全量 Final Run，不能写成 Lite test 排行榜成绩。详见[评测报告](../evals/reports/swebench-lite-dev-v41flash-completed-20261010/report.md)与[逐题结果](../evals/reports/swebench-lite-dev-v41flash-completed-20261010/results.csv)。

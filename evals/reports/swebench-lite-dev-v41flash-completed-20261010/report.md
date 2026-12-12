# SWE-bench Lite Dev：23 题有效结果汇总

**Resolved: 16 / 23 = 69.6%**

- Model: DeepSeek-V4.1-Flash (`deepseek-flash`)，Provider: DeepSeek，effort: high
- Tasks: 23
- Resolved: 16
- Unresolved: 7
- Infra Error: 0
- 新全量 Final Run：未启动，按用户修正目标补齐后停止
- One clean final trial per task: No（这是诊断轮补齐后的结果）
- Gold patch exposed to Agent: No
- Public web access during solving: No

这份结果属于官方 `princeton-nlp/SWE-bench_Lite` **dev 开发集**，不是 300 题 test 排行榜成绩。23题全部保留，以官方 SWE-bench Harness 的 resolved 为唯一解决指标；Agent 自称完成不计成功。真实 AgentLab 调用真实模型进行修改与测试，Codex 只搭建、排障和核查链路，没有替模型修改目标仓库，也未读取或提供 gold patch。

用户在恢复阶段修正目标：仅补跑缺少有效结果的4道存储故障题，23题都有成功或失败判定后停止，不再做新的全量 Final Run。已取消排队中的最终环境准备，未创建新的付费运行。本报告如实保留诊断中途修复传输和依赖环境的事实，不能称为统一最终版本的独立 clean run。

## 模型、版本与统一预算

| 项目 | 实际配置 |
| --- | --- |
| run ID | `20261010-011920-fb204411` |
| 官方数据 revision | `6ec7bb89b9342f664a54a6e0a6ea6501d3437cc2` |
| Harness | `swebench==4.1.0` |
| 固定解题 Runtime 源码 SHA-256 | `3d2a69ff3426023d14c6648e01ef5dc77c0353430bbf4de40c5c76a47182bc24` |
| 固定解题 Runtime 镜像 | `sha256:dc0bb2cc19d174c55b7260b9c9f1d8fa1f65dde2d36867eda516c4e6860ae725` |
| 模型 / 推理参数 | `deepseek-flash` / high，thinking enabled |
| 主轮数 / 共享真实模型调用数 | 80 / 80 |
| 主工具步骤 | 200 |
| 每题累计输入输出 / 累计输出 token | 5,000,000 / 120,000 |
| 每请求输出上限 | 16,384 token |
| Agent / 官方测试 timeout | 1800 / 1800 秒 |
| Subagent 总数 / 并发 / 深度 | 4 / 2 / 1 |
| 上下文 | 128,000 token；摘要预留20,000，可用108,000，95,000触发自动压缩 |
| Verification | `always`，正式验收机制 |
| 权限和沙箱 | `accept_edits` / container，非root，无危险绕过 |
| 每题 / 整轮费用上限 | 10.0 / 300.0 CNY |
| 宿主环境 | ARM Mac，Docker x86_64模拟，串行运行 |

模型与预算对全部题一致，正常失败不提高预算、不重跑。费用守卫按输入UTF-8字节做保守预留，可能在实际费用低于上限时停止；`paused_cost_budget`不代表账单已经用尽。temperature与seed未手工固定。供应商没有可冻结的模型权重revision，同名API可能升级。

## 基础设施修复与补跑记录

最初判定：11/23 resolved，7题遇到基础设施故障；修复后23题都获得有效判定。初次错误和所有实际调用保留，没有把基础设施错误直接改名成模型失败。

| 故障范围 | 处理方式 |
| --- | --- |
| marshmallow1359，DNS中断 | 修复转发链路，仅在HTTP发送前有限重试DNS；原故障留档，从干净环境补跑。该题在用户最后修正目标前已补齐 |
| pvlib1707、1072，NumPy2导致测试导入失败 | 统一环境探测约束numpy<2；原模型补丁原样重新评分，零额外模型请求 |
| pydicom1413，补丁导出时I/O错误 | 保留原失败attempt，恢复存储后从干净环境补跑 |
| pydicom901、1139、1256，镜像读取I/O错误 | 原本未进入模型；恢复存储后完成首次有效作答 |

磁盘故障由多版本任务镜像和并行预热积累导致。经用户授权重启Docker，恢复重启前的11个其他项目容器；只删除本次残留容器、86个可重建任务叠加镜像及构建缓存，未删除用户卷、项目源码或评测轨迹。构建缓存清理日志记录回收61.65GB，宿主空间随后恢复超过100GiB。恢复阶段串行执行，每题回收未引用的本次任务镜像，构建前检查空间，15GiB以下回收构建缓存、10GiB以下拒绝构建。最终轮预准备已取消。

历史依赖兼容策略按已安装环境事实触发：NumPy>=2约束numpy<2，pytest>=8约束pytest<8，已装VTK但缺libGL时补系统库；旧Python的元数据探测使用pkg_resources后备。使用独立兼容镜像和pip约束，不修改官方源码、隐藏测试、测试命令或resolved判定。全部23题做了不调用模型的中性补丁基线校准，原有PASS_TO_PASS全部通过、FAIL_TO_PASS按预期失败，见 `baseline-calibration.json`。

诊断过程中目标环境和转发器曾修复，逐attempt记录实际镜像；4道pvlib的解题/评分依赖镜像存在已记录差异，其中2道是原补丁重评；均可追溯到相同官方基础镜像。另有6道早期评分尚未记录Grader镜像ID，无法补证其严格一致。审计如实保留这些差异与缺失，不声称全部环境完全一致。不能将这轮汇总包装成完全统一环境的独立能力对照。

## 通用改进与隔离

本次还修复了容器非root临时Git目录、无操作cd的权限误判、Grep稳定分页、并发prepare覆盖数据快照、恢复重复改写任务耗时，以及晚到异常覆盖用量/补丁等通用问题；完整记录见 `修复记录.md`。全部修复按运行边界或环境事实触发，没有按题号、目标函数或答案硬编码。

解题实际经过Agent Loop、Context/Compact、正式Tool Registry/Executor、读写文件、Shell、Plan、Verification与Session，Subagent/Worktree能力保留且由模型自行选择。解题容器只挂载四字段题目请求和自身输出，不挂载完整数据集、宿主home、Docker socket或Grader。Git历史裁为当前checkout的深度一快照；Web/MCP关闭，internal网络只通模型转发器，真实凭据只在转发器中。隔离与导出检查见 `isolation-audit.json`、`audit.json`。

## 行为统计与费用

23次有效作答合计模型请求 729 次，累计输入 30,108,244、输出 546,849 token。包含原基础设施失败尝试的完整运行共记录 25 次作答、760 次模型请求、输入 30,816,626、输出 561,791 token；未知用量 1 次。累计输入包含重复上下文，并非单次上下文长度。

23次有效作答的估算费用为 56.4133 CNY。包括原失败尝试在内的完整实际费用不能确认，保留未知；用于预算核对的费用上界为 58.4441 CNY，不是账单。价格采用每百万token未缓存输入2、缓存输入0.04、输出8 CNY的保守高峰单价，可能高于低价时段实际账单。[DeepSeek价格来源](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)。

Compact触发 0 题；Subagent使用 0 题、共 0 个；Worktree使用 0 题。

逐题墙钟包括环境准备、模型作答和评分；`agent_seconds`另列纯作答时间。工具请求数包含失败/拒绝请求，另列实际执行步骤。最后测试从本地Shell输出提取；管道退出0不自动视为测试通过，无法识别时保留unknown。上述行为数据不替代官方判定。

| instance_id | 结果 | 墙钟秒 | 模型请求 | 工具请求 | 文件数 | 补丁行数 | 最后测试 | 停止原因 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `sqlfluff__sqlfluff-1625` | 失败 | 592.2 | 42 | 47 | 1 | 33 | passed | success |
| `sqlfluff__sqlfluff-2419` | 成功 | 219.0 | 16 | 19 | 1 | 14 | passed | success |
| `sqlfluff__sqlfluff-1733` | 成功 | 560.0 | 57 | 55 | 1 | 16 | passed | success |
| `sqlfluff__sqlfluff-1517` | 失败 | 529.6 | 46 | 63 | 1 | 64 | passed | success |
| `sqlfluff__sqlfluff-1763` | 成功 | 933.1 | 58 | 59 | 2 | 77 | failed | paused_cost_budget |
| `marshmallow-code__marshmallow-1359` | 成功 | 259.3 | 20 | 28 | 1 | 13 | passed | success |
| `marshmallow-code__marshmallow-1343` | 成功 | 143.6 | 27 | 35 | 1 | 13 | passed | success |
| `pvlib__pvlib-python-1707` | 成功 | 337.1 | 21 | 24 | 1 | 129 | passed | success |
| `pvlib__pvlib-python-1072` | 成功 | 219.4 | 24 | 24 | 1 | 13 | passed | success |
| `pvlib__pvlib-python-1606` | 成功 | 425.3 | 35 | 35 | 1 | 19 | passed | success |
| `pvlib__pvlib-python-1854` | 成功 | 328.2 | 17 | 20 | 1 | 26 | failed | success |
| `pvlib__pvlib-python-1154` | 成功 | 623.6 | 37 | 45 | 2 | 37 | passed | success |
| `pylint-dev__astroid-1978` | 失败 | 300.4 | 17 | 20 | 1 | 15 | passed | success |
| `pylint-dev__astroid-1333` | 失败 | 840.3 | 57 | 64 | 3 | 23 | passed | paused_cost_budget |
| `pylint-dev__astroid-1196` | 成功 | 429.1 | 46 | 55 | 1 | 27 | passed | success |
| `pylint-dev__astroid-1866` | 成功 | 239.3 | 22 | 24 | 2 | 27 | passed | success |
| `pylint-dev__astroid-1268` | 失败 | 312.3 | 20 | 23 | 1 | 15 | passed | success |
| `pyvista__pyvista-4315` | 成功 | 481.4 | 36 | 38 | 1 | 69 | passed | success |
| `pydicom__pydicom-1694` | 成功 | 197.1 | 21 | 21 | 1 | 14 | passed | success |
| `pydicom__pydicom-1413` | 成功 | 536.4 | 33 | 35 | 1 | 17 | unknown | success |
| `pydicom__pydicom-901` | 失败 | 302.8 | 36 | 51 | 1 | 27 | passed | success |
| `pydicom__pydicom-1139` | 失败 | 148.2 | 14 | 18 | 1 | 17 | passed | success |
| `pydicom__pydicom-1256` | 成功 | 186.3 | 27 | 27 | 2 | 36 | failed | success |

## 失败分析

- 测试未通过：6题。
- 超预算 / timeout：1题。

失败分类依据官方测试、补丁与正式轨迹；只在证据充分时细分原因，不把本地通过当作已解决。原5道正常失败没有重试，包括统一预算停止的astroid1333。模型有编辑、测试和验收行为；目前轨迹没有显示新的重复运行故障，但按用户修正目标未进行独立clean run，不能据此排除其他Runtime缺陷。

- `sqlfluff__sqlfluff-1625`：测试未通过；官方FAIL_TO_PASS失败1项，PASS_TO_PASS失败0项；停止原因 `success`。候选修改经过多次本地测试，但官方 FAIL_TO_PASS 中 CLI 用例仍失败。正式 Verification 也看到了该失败，却将既有测试期望视为应被新行为废弃并允许完成；候选没有同步修复或更新该测试。
- `sqlfluff__sqlfluff-1517`：测试未通过；官方FAIL_TO_PASS失败1项，PASS_TO_PASS失败0项；停止原因 `success`。候选将多分号引发的 RuntimeError 修为正常解析错误，本地多个测试集通过；官方新增多分号用例仍失败。Issue 正文对忽略多余分号还是触发规则没有明确选择，不能把模型的自述等同于官方验收通过。
- `pylint-dev__astroid-1978`：测试未通过；官方FAIL_TO_PASS失败1项，PASS_TO_PASS失败0项；停止原因 `success`。模型修改raw_building一处成员查询的warning抑制。本地相关套件279passed、21skipped、1xfailed，Verification据此允许finish；官方原有12项回归通过，新增捕获输出用例失败。
- `pylint-dev__astroid-1333`：超预算 / timeout；官方FAIL_TO_PASS失败1项，PASS_TO_PASS失败0项；停止原因 `paused_cost_budget`。57次真实模型请求，累计输入3758543、输出70008token；已知估算7.4193CNY，下一请求的保守预留超过统一token/费用预算，因此停止。最后一次本地相关测试75passed，官方补丁未解决新增用例。
- `pylint-dev__astroid-1268`：测试未通过；官方FAIL_TO_PASS失败1项，PASS_TO_PASS失败0项；停止原因 `success`。模型新增Unknown节点的字符串输出分支，选择返回Unknown文本。相关本地测试137passed/5skipped；官方原有91项回归通过，但新增as_string_unknown用例失败。
- `pydicom__pydicom-901`：测试未通过；官方FAIL_TO_PASS失败4项，PASS_TO_PASS失败0项；停止原因 `success`。存储恢复后的首次有效作答完成36次模型请求，正常success结束；官方FAIL_TO_PASS 1项通过、4项失败，无环境异常。现有证据只能确认候选未满足验收，不能猜测更细根因。
- `pydicom__pydicom-1139`：测试未通过；官方FAIL_TO_PASS失败1项，PASS_TO_PASS失败0项；停止原因 `success`。存储恢复后的首次有效作答正常结束，14次模型请求；官方测试统计：{'FAIL_TO_FAIL': {'failure': 0, 'success': 0}, 'FAIL_TO_PASS': {'failure': 1, 'success': 2}, 'PASS_TO_FAIL': {'failure': 0, 'success': 0}, 'PASS_TO_PASS': {'failure': 0, 'success': 38}}。未出现环境异常，保留候选未满足验收的失败判定，不根据有限状态猜测根因。

## 验证与产物

恢复所用宿主适配器的最新源码 `41eca0e9439f6e8f3c569688a1b9806dca959fbff9a7a6a6861803b795a35059` 已通过 `886 passed in 138.86s`，相关专项56项通过，CLI帮助正常。解题Runtime仍为上表原固定版本，不能把最新宿主的测试记录说成该旧源码的测试记录。此前偶发TUI快照失败、独立复跑和完整复跑日志均保留。此次范围修正只改运行编排和报告，没有改解题代码，因此没有重复执行生产代码全量测试。

产物包括 `results.json`、`results.csv`、`predictions.jsonl`、23份 `patches/`、全部实际attempt的 `traces/`、官方 `grading/` 报告与测试输出、原始 `infrastructure-events/`、源码快照、基线校准与核查文件。没有导出gold patch或完整隐藏测试数据。原运行目录：`/Users/yangshijie/Projects/AgentLab/.agentlab/evals/swebench/runs/20261010-011920-fb204411`。未执行Git提交，原有工作区改动保留。

这是经过开发集诊断及基础设施修复的有效结果汇总，样本小且并非独立clean run，不能推导为未见测试集成功率。按用户要求补齐后停止，没有启动新的全量Final Run，也没有重跑正常失败题来挑选结果。

## 简历候选表述

**使用真实DeepSeek-V4.1-Flash驱动AgentLab完成SWE-bench Lite Dev全23题评测，修复通用评测与运行问题并补齐基础设施故障，最终通过16题（69.6%）。**

这是开发集排错后的汇总，不能写成官方Lite test成绩或独立clean Final成绩。

参考：[官方数据集](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Lite)、[官方评测指南](https://www.swebench.com/SWE-bench/guides/evaluation/)。

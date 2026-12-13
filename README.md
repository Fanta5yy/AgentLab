# AgentLab

AgentLab 是一个面向多 Bot 协作的本地优先工作台。底层的 Python 执行引擎（Harness）负责让一个智能体在工作区里完成任务。上层的 Python 服务负责连接 Web 客户端，后续将在这一层管理 Bot、房间和协作过程。

**Phase 1 已完成，Python 平台可以托管单会话执行。** 在已授权的本地工作区里，平台可以连续对话、接收流式事件、处理审批、取消执行和恢复指定会话。终端仍可独立运行。Web 正式页只连接服务并展示空工作区，房间与私聊暂时只在开发预览中演示。

![AgentLab 开发预览，展示三位示例成员在房间中讨论接口](docs/images/workspace-preview.png)

*上图来自开发预览。示例对话在浏览器内回放，不调用模型。Web 界面由 [OpenMausBot 的开源前端](third_party/README.md) 裁剪而来。*

## 运行

### 打开本地工作台

需要 Python 3.11+、uv、Node.js 和 pnpm。首次启动无需模型密钥。先在仓库根目录启动服务。

```bash
uv run --extra server agentlab-server
```

另开终端，在同一仓库中启动 Web 客户端。

```bash
cd frontend
pnpm install --frozen-lockfile
pnpm dev
```

- [本地工作区](http://127.0.0.1:5188/) 通过 SSE 握手并读取真实快照。启动成功后显示“本地服务已连接”。
- [示例工作区](http://127.0.0.1:5188/preview.html) 仅在开发时提供。可切换房间、私聊、查看代码块、引用与提及成员。消息刷新后清空。
- [健康检查](http://127.0.0.1:8811/api/health) 用于排查连接问题。修改端口、构建和测试见[开发指南](docs/development.md)。

### 执行真实任务

在仓库根目录独立启动终端界面。首次使用时通过 `/providers` 配置连接，使用 `/model` 选择模型。模型请求可能产生费用。

```bash
uv run agentlab
# 或指定实际工作目录
uv run agentlab --cwd /path/to/project
```

也可以在 Python 中直接调用 [`AgentLabRuntime`](docs/harness.md#在-python-中运行一次)。两种入口均可独立使用，无需启动平台服务。

平台开发请从[托管执行示例](docs/execution.md#从一个例子开始)开始。使用 `open_session` 打开会话，通过 `start_turn` 取得本轮句柄，读取事件、答复交互或主动停止。

## 代码怎样协作

```mermaid
flowchart LR
  Web["Web 工作台"] <-->|HTTP / SSE| Server["Python 平台服务"]
  Server -->|管理生命周期| Host["ExecutionHost"]
  Host -->|按需打开| Execution["ExecutionSession"]
  Execution -->|托管模式| Runtime["AgentLabRuntime"]
  TUI["终端 / Python 调用方"] -->|独立模式| Runtime
  Runtime --> Loop["模型与工具循环"]
  Runtime --> Session["会话与恢复"]
  Loop --> Policy["权限与工作区保护"]
```

同一个执行引擎提供两种运行策略。独立模式保留 Goal 续跑和任务调度，托管模式只执行平台明确提交的一轮。服务启动时仅创建宿主。访问首页不会创建模型会话，也不会读取历史对话。

| 目录 | 职责 |
| --- | --- |
| [agentlab/](agentlab/) | 单会话执行引擎、模型适配、工具、审批、上下文、会话存储与独立终端 |
| [agentlab_server/](agentlab_server/) | 进程生命周期、只读接口、事件连接与执行入口 |
| [frontend/](frontend/) | React 客户端、会话视图、交互与独立预览数据 |
| [tests/](tests/) | 运行时、终端、服务接口和依赖方向测试 |
| [future/](future/README.md) | 各阶段边界和验收条件 |

## 设计与使用

- [总体架构](docs/architecture.md) 解释平台、执行引擎与终端之间的依赖方向，以及单会话任务与多 Bot 协作的区别。
- [托管执行](docs/execution.md) 说明调用示例、事件和停止原因、审批超时、环境与恢复边界。
- [前端迁移与接口](docs/frontend.md) 说明具体复用了什么、怎样连接服务、预览数据在哪里隔离。
- [单会话执行与工具](docs/harness.md) 介绍模型循环、文件修改、上下文压缩、Task、Goal、子代理和 Session v11。
- [终端命令](docs/cli.md) 与[配置和权限](docs/configuration.md) 覆盖模型、工作区、Shell、Skills 与日常操作。
- [开发指南](docs/development.md) 与[执行层评测](docs/evals.md) 提供回归命令、确定性场景和历史结果。

下一步接通单 Bot 的真实 Web 私聊，验证发送、停止和刷新恢复。阶段顺序见[实施路线](future/README.md)。

## 许可与来源

AgentLab 原创代码采用 [MIT](LICENSE)。复用的 OpenMausBot 前端代码保留 Apache-2.0 许可，相关 T3 Code 代码保留 MIT 许可。版本、修改范围、许可和署名见[第三方说明](third_party/README.md)。

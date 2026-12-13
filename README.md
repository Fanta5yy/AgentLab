# AgentLab

AgentLab 是一个面向多 Bot 协作的本地优先工作台。底层的 Python 执行引擎（Harness）负责让一个智能体在工作区里完成任务。上层的 Python 服务负责连接 Web 客户端，后续将在这一层管理 Bot、房间和协作过程。

**Phase 2 已接通单 Bot 真实私聊。** 为服务指定一个本地项目，在浏览器里与 AgentLab 连续对话、引用消息、查看流式回复和工具进度、答复请求或停止执行。刷新页面可以接回正在执行的一轮，重启服务可以继续原私聊。终端仍可独立运行。多人房间目前只在开发预览中演示。

![AgentLab 单 Bot 私聊与写入审批](docs/images/private-chat.png)

*上图来自正式私聊页面，使用临时项目和模拟模型触发真实文件审批。另见[多人房间预览](docs/images/workspace-preview.png)。Web 界面由 [OpenMausBot 的开源前端](third_party/README.md) 裁剪而来。*

## 运行

### 打开本地工作台

需要 Python 3.11+、uv、Node.js 和 pnpm。在仓库根目录启动服务，`--workspace` 指向允许 AgentLab 操作的项目。首次发消息前，在 `uv run agentlab` 的终端界面里用 `/providers` 配置连接、`/model` 选择模型。已有本地配置可以直接复用。发送消息可能产生模型费用，工具可能改动项目文件。

```bash
uv run --extra server agentlab-server --workspace /path/to/project
# 若希望直接在当前项目工作，可将上面的路径替换为 .
```

另开终端，在同一仓库中启动 Web 客户端。

```bash
cd frontend
pnpm install --frozen-lockfile
pnpm dev
```

- [本地工作区](http://127.0.0.1:5188/) 通过 SSE 握手并读取真实快照。打开 **AgentLab** 即可发送文字。省略 `--workspace` 则显示空工作区，无须密钥，也不会创建聊天数据库。
- 输入 `/` 打开[网页命令菜单](docs/chat.md#网页命令)。先用 `/status` 检查配置，按需切换 `/model` 和 `/effort`。用 `/clear` 新开对话、`/resume` 找回历史。网页仅操作当前项目，连接凭据和后台任务由独立终端管理。
- [示例工作区](http://127.0.0.1:5188/preview.html) 仅在开发时提供。可切换房间、私聊、查看代码块、引用与提及成员。消息刷新后清空。
- [健康检查](http://127.0.0.1:8811/api/health) 用于排查连接问题。修改端口、构建和测试见[开发指南](docs/development.md)。

每个项目同一时刻只运行一个私聊服务。请保持回环地址监听，勿将开发代理或服务端口开放到局域网或公网。聊天记录、权限与恢复方式见[单 Bot 私聊](docs/chat.md)。

终端和托管私聊共用 [DeepSeek 网页搜索与抓取](docs/configuration.md#网页搜索与抓取)。配置官方 DeepSeek 密钥后，即使选择其他对话模型，也能直接使用这两个工具。默认免审批，查询词或网址会发送给 DeepSeek，成功请求按次计费。

### 独立运行终端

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
  Server --> Chat["ChatService / Coordinator"]
  Chat --> History["SQLite 私聊历史"]
  Chat -->|托管执行| Host["ExecutionHost"]
  Host -->|按需打开| Execution["ExecutionSession"]
  Execution -->|托管模式| Runtime["AgentLabRuntime"]
  TUI["终端 / Python 调用方"] -->|独立模式| Runtime
  Runtime --> Loop["模型与工具循环"]
  Runtime --> Session["会话与恢复"]
  Loop --> Policy["权限与工作区保护"]
```

同一个执行引擎提供两种运行策略。独立模式保留 Goal 续跑和任务调度，托管模式只执行平台明确提交的一轮。私聊模式从 SQLite 加载历史，按需打开托管会话。启动时如有未结束的轮次，会核对执行账本，不主动补跑。

| 目录 | 职责 |
| --- | --- |
| [agentlab/](agentlab/) | 单会话执行引擎、模型适配、工具、审批、上下文、会话存储与独立终端 |
| [agentlab_server/](agentlab_server/) | 私聊服务、消息持久化、快照、事件重放与托管执行入口 |
| [frontend/](frontend/) | React 客户端、会话视图、交互与独立预览数据 |
| [tests/](tests/) | 运行时、终端、服务接口和依赖方向测试 |
| [future/](future/README.md) | 各阶段边界和验收条件 |

## 设计与使用

- [总体架构](docs/architecture.md) 解释平台、执行引擎与终端之间的依赖方向，以及单会话任务与多 Bot 协作的区别。
- [单 Bot 私聊](docs/chat.md) 与 [Web API](docs/api.md) 说明发送幂等、会话绑定、审批、断线补发和崩溃恢复。
- [托管执行](docs/execution.md) 说明调用示例、事件和停止原因、审批超时、环境与恢复边界。
- [前端迁移与接口](docs/frontend.md) 说明具体复用了什么、怎样连接服务、预览数据在哪里隔离。
- [单会话执行与工具](docs/harness.md) 介绍模型循环、文件修改、上下文压缩、Task、Goal、子代理和 Session v11。
- [终端命令](docs/cli.md) 与[配置和权限](docs/configuration.md) 覆盖模型、工作区、Shell、Skills 与日常操作。
- [开发指南](docs/development.md) 与[执行层评测](docs/evals.md) 提供回归命令、确定性场景和历史结果。

下一步是多 Bot 私聊，先验证各自的上下文、权限、消息和取消互不串用。阶段顺序见[实施路线](future/README.md)。

## 许可与来源

AgentLab 原创代码采用 [MIT](LICENSE)。复用的 OpenMausBot 前端代码保留 Apache-2.0 许可，相关 T3 Code 代码保留 MIT 许可。版本、修改范围、许可和署名见[第三方说明](third_party/README.md)。

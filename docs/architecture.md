# AgentLab 总体架构

[返回首页](../README.md) · [前端与协议](frontend.md) · [分阶段路线](../future/README.md)

## 为什么分层

一个 Bot 可以参加多个房间。一次房间讨论可能有多人发言，每个参与者又可能需要读取文件、审批操作、调用模型和恢复自己的上下文。把房间直接做成一个现有会话，会把“用户在房间看到了什么”和“某个执行者可以读到什么”绑在一起。

AgentLab 将这两类问题分开。平台决定由谁参与、任务交给谁、哪些结果对用户可见。Harness 负责一个工作区内的执行，包括工具权限、上下文预算、文件事务和会话记录。Phase 0 先确定代码依赖和验证入口，平台业务将在后续阶段实现。

## 现有代码边界

```text
frontend/
  src/main.tsx                  正式入口，连接本地 API
  src/preview.tsx               开发预览，仅使用内存样例
  src/state/                    快照解码、视图状态和流式渲染
  src/components/               会话、侧栏、消息和输入区
agentlab_server/
  __main__.py  config.py        启动、端口与监听范围
  app.py                        服务生命周期、路由和错误响应
  api/                          只读 HTTP 与 SSE
  contracts.py                  传输对象与字段别名
  execution.py                  受信任的 Python 执行入口
agentlab/
  cli.py  tui/                  独立终端入口
  runtime/                      AgentLabRuntime，管理一个活动会话
  core/  context/  providers/   模型循环、上下文和模型协议
  tools/  workspace/  security/  工具、副作用与权限
  session/  storage/            恢复视图与持久化
```

1. 浏览器只依赖[公开的通信契约](frontend.md#启动协议)。从服务端拿到的数据是为显示挑选过的字段，前端无法通过该接口读取密钥、任意路径或原始 transcript。
2. [服务端](../agentlab_server/app.py)管理进程级资源。[执行入口](../agentlab_server/execution.py)是平台中唯一导入 Harness 的模块。HTTP 路由当前不调用执行入口。
3. Harness 可以独立用于脚本或 TUI。它不反向依赖平台、浏览器或服务框架。终端仍直接调用运行时，不要求本地服务在线。依赖方向由[架构测试](../tests/test_architecture.py)检查。

## 三条可验证的路径

### 工作台启动

```mermaid
sequenceDiagram
    participant W as 浏览器
    participant S as AgentLab Server
    S->>S: 启动时生成 serverId
    W->>S: GET /api/events
    S-->>W: hello + serverId
    W->>S: GET /api/bots
    S-->>W: serverId + bots + groups
    W->>W: 校验实例一致，显示空工作区
    Note over W,S: 断开后重新握手并拉取快照
```

这条路径无需模型配置，也不会初始化工作区或写入会话。开发预览则直接在浏览器生成视图数据，两个入口共享组件。

### 平台调用 Harness

[执行测试](../tests/server/test_execution.py)在临时目录中用 `async with open_runtime(...)` 进入一个真实运行时，注入模拟模型，调用一次 `run_prompt()` 并检查结果。退出上下文时 `finally` 关闭运行时，调用方抛错也会释放资源。此处验证的是直接调用能力。未来 Bot 身份、所有权和工作区授权需要由平台明确建立。

同一 Python 进程可以直接传递异步回调、取消信号和结构化结果，现阶段无需另起 Harness 守护进程、维护两份 RPC 模型或解析终端输出。代价是不同运行共享进程、环境与故障范围。进程内调用本身不提供隔离。

### 终端执行

`agentlab → AgentLabRuntime.submit → 调度 → CodingAgent.run → 模型与工具 → 会话记录`。终端负责交互，执行层负责副作用。可恢复事实在单会话存储中，UI 流式片段和排队草稿有各自的生命周期。详见[执行层](harness.md)。

## 如何借鉴 OpenMausBot

| 从上游保留的思路 | AgentLab 的处理 |
| --- | --- |
| Bot 与房间共用会话导航，消息按线程呈现 | 沿用私聊、房间、成员与线程的视图语义，先用预览验证交互 |
| 初始快照与持续事件分开 | 保留两个读取通道，先实现握手与整份快照，暂不承诺增量回放 |
| 对话渲染与流式文本更新分开 | 复用批处理、文本合并、分块和滚动跟随，隔离渲染器内部事件 |
| 上层组织协作，下层负责执行 | Python 平台只连接本地 AgentLab。暂不引入多引擎注册表、引擎安装器或跨进程适配协议 |

上游的会话路由、房间调度和任务交接可作为后续参考。本仓库独立实现 Python 服务，接口只覆盖当前客户端所需部分。上游版本与代码来源见[第三方说明](../third_party/README.md)。

## 接入真实任务前要验证的四件事

- **谁能继续执行。** [运行时](../agentlab/runtime/engine.py)在一次输入后可能继续检查 Goal 并启动或唤醒 [TaskScheduler](../agentlab/runtime/scheduler.py)。平台如果再自行派单，可能重复执行。接入单 Bot 前应明确哪一层拥有续跑权，同时保留终端现有行为。
- **哪些状态可以共享。** Bot 是参与者，房间是共同讨论空间，线程是展示上下文，Session 保存某次执行的历史。现有 Subagent 和 Team mailbox 属于会话内部机制。身份、线程与会话的映射留到实际接入时确定。
- **谁批准副作用。** 目前执行入口只接受服务端已批准的本地目录，路径规范化不能替代授权。Web 尚无审批通路。接入前要验证拒绝、取消、断线与迟到批准的行为，并复用已有工具权限和文件写入时的版本校验。
- **多个执行者怎样隔离。** 现有环境加载、凭据选择和共享工作区要先做并发验证。单次编辑的版本校验无法保证两个任务不会相互影响。只有验证过上下文、路径和资源归属，才能扩大并发范围。

这些是阶段验收时要回答的问题。当前没有预设数据库表、通用消息总线、调度算法或多租户模型。

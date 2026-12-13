# AgentLab 总体架构

[返回首页](../README.md) · [前端与协议](frontend.md) · [分阶段路线](../future/README.md)

## 为什么分层

一个 Bot 可以参加多个房间。一次房间讨论可能有多人发言，每个参与者又可能需要读取文件、审批操作、调用模型和恢复自己的上下文。把房间直接做成一个现有会话，会把“用户在房间看到了什么”和“某个执行者可以读到什么”绑在一起。

AgentLab 将这两类问题分开。平台决定由谁参与、任务交给谁、哪些结果对用户可见。Harness 负责一个工作区内的执行，包括工具权限、上下文预算、文件事务和会话记录。平台已经能在进程内托管一次执行，并把执行结果交付给一条真实私聊。多 Bot 的身份、路由和协作仍待实现。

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
  api/                          空工作区协议、私聊 HTTP 与 SSE
  chat/service.py               私聊绑定、去重、引用与轮次接收
  chat/coordinator.py           单一事件消费者、卡片更新与终态提交
  chat/projection.py            公开文本与仅在等待时可查的交互详情
  database.py  chat/repository.py  SQLite 连接、历史和轮次事务
  event_hub.py                  浏览器事件游标与有限重放
  contracts.py                  传输对象与字段别名
  execution.py                  执行宿主、托管会话、Harness 适配
  turns.py                      执行句柄、状态与结果
  events.py  decisions.py       有界事件流、交互请求和答复
agentlab/
  cli.py  tui/                  独立终端入口
  runtime/                      单会话入口、模式、单轮执行和交互队列
  core/  context/  providers/   模型循环、上下文和模型协议
  tools/  workspace/  security/  工具、副作用与权限
  session/  storage/            恢复视图与持久化
```

1. 浏览器只依赖[公开的通信契约](frontend.md#启动协议)。从服务端拿到的数据是为显示挑选过的字段，前端无法通过该接口读取密钥、任意路径或原始 transcript。
2. [服务端](../agentlab_server/app.py)管理进程级资源。[执行入口](../agentlab_server/execution.py)是平台中唯一导入 Harness 的模块。HTTP 路由把操作交给 ChatService，执行层对外只暴露句柄和结构化结果。
3. Harness 可以独立用于脚本或 TUI。它不反向依赖平台、浏览器或服务框架。终端仍直接调用运行时，不要求本地服务在线。依赖方向由[架构测试](../tests/test_architecture.py)检查。

## 三条可验证的路径

### 工作台启动

```mermaid
sequenceDiagram
    participant W as 浏览器
    participant S as AgentLab Server
    S->>S: 启动时生成 serverId
    W->>S: GET /api/events
    opt 私聊首次连接或服务已重启
        S-->>W: session.required
        W->>S: POST /api/session
        S-->>W: 本机 HttpOnly Cookie
        W->>S: GET /api/events
    end
    S-->>W: hello + serverId
    W->>S: GET /api/bots
    S-->>W: serverId + bots + groups
    W->>W: 校验实例，合并快照之后的增量
    Note over W,S: 私聊断开后优先从客户端已应用的游标续接
```

没有指定工作区时只返回空列表。指定 `--workspace` 会为该项目打开平台数据库，正常浏览历史无须调用模型。首次发送或执行需要运行时的命令时才打开或恢复托管会话，启动时有未完成轮次则提前对账。开发预览则直接在浏览器生成视图数据，两个入口共享组件。

### 平台调用 Harness

服务启动时创建轻量的 `ExecutionHost`。可信 Python 调用方打开 `ExecutionSession`，每次输入获得独立的 `TurnHandle`。平台只通过句柄订阅进度、答复、取消和等待。四种交互回调经运行时公共队列串行处理，终端与平台分别决定如何展示和答复。见[调用和恢复示例](execution.md)与[执行测试](../tests/server/test_execution.py)。

同一 Python 进程可以直接传递异步回调、取消信号和结构化结果，现阶段无需另起 Harness 守护进程、维护两份 RPC 模型或解析终端输出。代价是不同运行共享进程、环境与故障范围。进程内调用本身不提供隔离。

### 终端执行

`agentlab → AgentLabRuntime.submit → 调度 → CodingAgent.run → 模型与工具 → 会话记录`。终端负责交互，执行层负责副作用。可恢复事实在单会话存储中，UI 流式片段和排队草稿有各自的生命周期。详见[执行层](harness.md)。

## 如何借鉴 OpenMausBot

| 从上游保留的思路 | AgentLab 的处理 |
| --- | --- |
| Bot 与房间共用会话导航，消息按线程呈现 | 沿用私聊、房间、成员与线程的视图语义，私聊使用真实数据，房间用预览验证交互 |
| 初始快照与持续事件分开 | 同一服务实例内按游标有限重放，重启或缺帧后重取快照 |
| 对话渲染与流式文本更新分开 | 复用批处理、文本合并、分块和滚动跟随，隔离渲染器内部事件 |
| 上层组织协作，下层负责执行 | Python 平台只连接本地 AgentLab。暂不引入多引擎注册表、引擎安装器或跨进程适配协议 |

上游的会话路由、房间调度和任务交接可作为后续参考。本仓库独立实现 Python 服务，接口只覆盖当前客户端所需部分。上游版本与代码来源见[第三方说明](../third_party/README.md)。

## 已经确定的执行边界

- [运行策略](../agentlab/runtime/policy.py)决定能否续跑。独立模式保留调度，托管模式不检查 Goal、不启动 TaskScheduler、不接收后台结果唤醒。单轮内模型重试、工具调用、验证和压缩仍由 Harness 负责。
- 宿主先获得工作区授权，再打开会话。每个宿主绑定一个工作区，同时最多一个会话，每个会话同时最多一轮。不同会话共享真实文件，版本校验只保护具体变更。
- 审批仅对当前请求有效。没有交互处理方时拒绝需要确认的操作。文件写入仍经过权限、预览与版本校验。托管执行的内部事件不能直接发给浏览器。
- 终端和托管复用 Session v11 格式，分目录存储。只有明确指定托管 session ID 才会恢复历史，重开不会重新执行中断的工具。

## 持久化与后续边界

默认 Bot 可保存多条私聊线程，当前选中的线程按需绑定一个托管 session。切换前关闭上一个会话，所有标签页同步刷新。SQLite 存展示消息、选中状态和轮次状态，Session v11 存模型上下文与工具事实。二者通过服务端签发的 turn ID 关联。崩溃后只补写已有的可靠结果，详见[私聊设计](chat.md)与[接口契约](api.md)。

Phase 3 将处理多个独立 Bot 的身份、配置和会话隔离。现有 Subagent 和 Team mailbox 仍在单个执行会话内工作。房间调度、共享文件冲突和跨 Bot 委派需要单独验证。

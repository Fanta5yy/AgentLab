# Web 前端迁移与接口

[总体架构](architecture.md) · [开发指南](development.md) · [源码与许可](../third_party/README.md)

## 迁移原则

优先移入已有的交互和渲染代码。凡是需要知道“谁能执行、如何启动引擎、如何操作工作区”的地方，都收回 Python 平台决定。当前只实现启动所需的通信。

| 模块 | 保留或调整 |
| --- | --- |
| [侧栏](../frontend/src/components/Sidebar.tsx) | 保留原有拖动与键盘调宽逻辑，精简会话导航和搜索。折叠后只显示头像，手机使用抽屉 |
| [聊天](../frontend/src/components/ChatView.tsx)与[房间](../frontend/src/components/GroupView.tsx) | 普通房间复用消息列表、气泡、成员和输入区。私聊复用同一视图。暂不开放多话题、目标房间或真实审批 |
| [输入区](../frontend/src/components/Composer.tsx) | 复用列表编辑、提及边界、发送按钮和引用交互。只有预览注入本地发送函数 |
| [流式文本](../frontend/src/state/live-reply.ts) | 复用逐帧合并、文本节奏、最终消息去重、Markdown 分块与滚动跟随。只在预览中回放示例 |
| [Markdown](../frontend/src/components/ChatMarkdown.tsx) | 支持表格、代码块和数学公式。按需加载渲染器与 Shiki 语法，图片只展示替代文本 |
| [状态](../frontend/src/state/workspace.ts) | 保留应用状态订阅和批量刷新，简化 reducer 与类型。当前 Python 服务不提供上游完整事件协议 |
| 外观与偏好 | 沿用浅色、深色主题与本地字体包。使用 AgentLab 独立名称、图标和中英文字典。主题、语言、侧栏宽度保存在浏览器 |

迁移不包含上游 Node 后端、Electron 桥、引擎选择和安装、云端账户、远程接入、企业目录与品牌素材。上游完整页面依赖这些服务，直接保留会产生无效请求和不可用的操作。以后按实际能力逐项开放入口。

## 两个入口

- [main.tsx](../frontend/src/main.tsx) 创建空 store，启动 [connect](../frontend/src/state/api.ts)。连接失败时显示断开状态并重试，不导入样例。
- [preview.tsx](../frontend/src/preview.tsx) 使用独立的样例字典、内存列表和定时回放。不连接平台、不发模型请求、不持久化消息。示例工具记录和批准卡片只展示内容。
- [App.tsx](../frontend/src/App.tsx) 根据当前状态渲染共享组件。生产构建只以 `index.html` 为入口，开发链接由 `import.meta.env.DEV` 控制。`pnpm preview` 预览的是生产产物，示例页只在 `pnpm dev` 中存在。

## 启动协议

服务只监听 `127.0.0.1`。浏览器使用同源相对路径，由 Vite 的开发和产物预览代理转发。下面三个接口只允许 GET。字段以 [Pydantic 模型](../agentlab_server/contracts.py) 为准，网络上使用小驼峰命名。

| 路径 | 内容 | 时机 |
| --- | --- | --- |
| `/api/health` | `{"status":"ok","serverId":"…"}` | 人工或脚本探测，无需打开事件流 |
| `/api/events` | `text/event-stream`，首帧为 `data: {"kind":"hello","serverId":"…"}` | 页面启动或重新连接。之后每 15 秒发送一条注释心跳 |
| `/api/bots` | `{"serverId":"…","bots":[],"groups":[]}` | 收到握手后读取当前快照 |

`serverId` 在每次服务生命周期开始时生成，仅用来识别同一次启动。快照预留的会话字段为 `id`、`name`、`threadId`，两个列表当前始终为空。`frontend/shared/runtime-events.ts` 仅描述渲染器输入，不能把其中的事件当成服务能力。

首次连接等待握手和快照最多 10 秒。请求失败、格式错误、实例不符或事件流中断时，客户端取消旧请求，关闭旧连接，3 秒后重新握手。当前重连重新读取整份快照，不支持按游标补发事件。Vite 在上游连接异常关闭时结束下游事件流，避免浏览器误以为服务仍在线。

HTTP 失败保留原状态码。比如对 `/api/bots` 发送 POST 返回 405，响应体形如 `{"error":{"code":"http_405","message":"Method Not Allowed"}}`。已经建立的 SSE 连接通过断流触发重连。

## 下一次接入

[托管执行](execution.md)已提供进程内事件。它们含本机交互信息，不能按原样接入 SSE。接入真实私聊时再扩展接口，从可持久化的消息、增量、结束和取消语义出发，映射到现有视图。同步修改 Python 契约、TypeScript 解码和前后端测试。预览入口继续独立存在，便于离线调界面。

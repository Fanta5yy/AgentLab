# Web 前端迁移与接口

[总体架构](architecture.md) · [开发指南](development.md) · [源码与许可](../third_party/README.md)

## 迁移原则

优先移入已有的交互和渲染代码。凡是需要知道“谁能执行、如何启动引擎、如何操作工作区”的地方，都收回 Python 平台决定。默认 Bot 接通本机平台，房间仍限独立预览。

| 模块 | 保留或调整 |
| --- | --- |
| [侧栏](../frontend/src/components/Sidebar.tsx) | 保留原有拖动与键盘调宽逻辑，精简会话导航和搜索。折叠后只显示头像，手机使用抽屉 |
| [聊天](../frontend/src/components/ChatView.tsx)与[房间](../frontend/src/components/GroupView.tsx) | 普通房间复用消息列表、气泡、成员和输入区。私聊复用同一视图。真实私聊可加载更早的历史、停止或答复当前操作 |
| [输入区](../frontend/src/components/Composer.tsx) | 复用列表编辑、提及边界、发送按钮和引用交互。正式页注入私聊操作，预览注入内存发送函数，运行中允许编辑下一条草稿 |
| [流式文本](../frontend/src/state/live-reply.ts) | 复用逐帧合并、文本节奏、最终消息去重、Markdown 分块与滚动跟随。中文可在汉字和常用标点后绘制，临时消息按 item ID 收束 |
| [Markdown](../frontend/src/components/ChatMarkdown.tsx) | 支持表格、代码块和数学公式。按需加载渲染器与 Shiki 语法，图片只展示替代文本 |
| [状态](../frontend/src/state/workspace.ts) | 保留应用状态订阅和批量刷新，简化 reducer 与类型。当前 Python 服务不提供上游完整事件协议 |
| 外观与偏好 | 沿用浅色、深色主题与本地字体包。使用 AgentLab 独立名称、图标和中英文字典。主题、语言、侧栏宽度保存在浏览器 |

迁移不包含上游 Node 后端、Electron 桥、引擎选择和安装、云端账户、远程接入、企业目录与品牌素材。上游完整页面依赖这些服务，直接保留会产生无效请求和不可用的操作。以后按实际能力逐项开放入口。

## 两个入口

- [main.tsx](../frontend/src/main.tsx) 创建空 store，启动 [connect](../frontend/src/state/api.ts)。连接失败时显示断开状态并重试，不导入样例。
- [preview.tsx](../frontend/src/preview.tsx) 使用独立的样例字典、内存列表和定时回放。不连接平台、不发模型请求、不持久化消息。示例工具记录和批准卡片只展示内容。
- [App.tsx](../frontend/src/App.tsx) 根据当前状态渲染共享组件。生产构建只以 `index.html` 为入口，开发链接由 `import.meta.env.DEV` 控制。`pnpm preview` 预览的是生产产物，示例页只在 `pnpm dev` 中存在。

## 启动协议

服务仅监听 `127.0.0.1`。浏览器经 Vite 开发或生产预览代理访问同源 `/api`。不指定工作区时，旧有的 `GET /api/health`、`GET /api/events` 和 `GET /api/bots` 仍只提供健康状态、握手心跳和空工作区。指定工作区后的完整协议见 [Web API](api.md)。

[连接管理](../frontend/src/state/api.ts)先开流，遇到 `session.required` 才通过带自定义头的同源请求建立会话。收到 `hello` 后读取快照，暂存取数期间到达的帧。用快照游标丢弃已经包含的变化。启动超过 10 秒、格式错误、实例不符或断流，关闭旧连接，取消旧请求，3 秒后重连。Vite 转发带查询参数的 SSE 时也处理上游异常关闭。

## 私聊交互

- [命令菜单](../frontend/src/components/SlashCommandMenu.tsx)复用上游列表与键盘交互。[命令解析](../frontend/src/lib/composer-commands.ts)只检查开头的命令，菜单没加载好也不能误把控制操作发送给模型。[命令面板](../frontend/src/components/CommandPanel.tsx)展示本次结果、模型选项、历史或确认按钮。主题和 Vim 开关保存在浏览器，草稿只在本页按线程暂存。
- [打字机节奏](../frontend/src/lib/stream-pacer.ts)按可见文字间隔补帧。一次新增超过 6 个字符时分帧追上，收到最终消息后仍可在同一气泡中绘完。页面长时间切到后台后直接追上。流式显示的次数和模型返回的分块数可以不同。

- [发送与对账](../frontend/src/state/chat.ts)沿用上游 `optimisticUserMessage`、`sendArrived`、`sendReconciled`。点击后先显示本地气泡。HTTP 回执或 SSE 消息先到都按 `sendId` 替换，重连拉快照也保留未确认的本地条目。网络错误最多延迟 0.5、1.5、3 秒重试，明确拒绝时显示失败行。手动重试沿用原 ID。未发送草稿和失败条目只存在当前页面。
- [渲染器](../frontend/src/state/live-reply.ts)在 reducer 外暂存流式文本，按帧批量绘制。写入最终气泡前先刷新帧队列，再用 `noteLiveReplyMessage` 把同一个 `itemId` 绑定到已保存消息。工具前的说明由 `item.discarded` 移除。快照中的 `activeTurn` 可以重建正在显示的文本和待答请求。
- [审批卡片](../frontend/src/components/ApprovalCard.tsx)仅在等待状态读取详情。失效后只保留摘要和结果。选择题可单选、填写其他答案或按标签多选。执行中的发送按钮变成停止按钮，停止只针对点击时那一轮。
- 早期消息按 `seq` 向前翻页。插入历史前记录首个可见行及偏移，布局完成后用上游 `rowScrollTop` 恢复阅读位置。失败重试、停止、过期请求均不会自动创建新的执行。

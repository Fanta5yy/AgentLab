# 本地私聊 Web API

[私聊实现](chat.md) · [前端](frontend.md) · [开发验证](development.md)

工作区由 `agentlab-server --workspace <目录>` 绑定。以下路径都以 `/api` 开头。省略工作区时仅有原有的只读启动接口，见[启动协议](frontend.md#启动协议)。

## 本机会话

服务监听 `127.0.0.1`。使用同源相对 URL，Host 限 `127.0.0.1` 或 `localhost`。有 Origin 时须为同一 HTTP 来源，有 Sec-Fetch-Site 时须为 `same-origin`。所有 POST 使用 `Content-Type: application/json` 与 `X-AgentLab: 1`，不开放 CORS。

浏览器先订阅事件。未建立会话时，流只返回 `{"kind":"session.required"}` 并结束。向 `POST /session` 发送 `{}`，服务返回实例标识并设置 `HttpOnly`、`SameSite=Strict`、路径为 `/api` 的 Cookie。随后重新连接。Cookie 随服务重启失效。此机制用于隔离跨站浏览器请求，本机其他进程仍能建立会话。请勿暴露端口或配置外部反向代理。

## 请求与响应

| 方法和路径 | 输入 | 成功结果 |
| --- | --- | --- |
| `GET /health` | 无 | `status=ok`、`serverId`，无需 Cookie |
| `GET /bots?messages=50` | 1–100 条 | `serverId`、`cursor`、`bots` 和空 `groups` |
| `GET /threads/{threadId}/messages?before=101&limit=50` | 可选的排他上界，数量 1–100 | `messages` 从旧到新，`hasMore` 与 `nextBefore` 用于前翻 |
| `GET /threads/{threadId}/commands` | 当前线程 | `commands` 中每项含 `name`、`aliases`、`description`、`kind`（`builtin` 或 `skill`），名称不带斜杠 |
| `POST /threads/{threadId}/commands` | `text` 为含斜杠的完整命令，最多 32000 字符。按需附带 `turnId`、`confirmation` | `text` 为面板正文，按需返回模型或推理强度的可选值 `choices`、`threads`（每项含 `id/label/at`）、更新的 `commands` 或待确认的 `confirmation` |
| `POST /bots/agentlab/messages` | `threadId`、`sendId`（UUID）、`text`（非空，最多 32000 字符）、可选 `replyToId` | 202，`ok`、`threadId`、`turnId`、`message`。此时本轮已接收，模型可能还未开始 |
| `POST /bots/agentlab/interrupt` | `threadId`、`turnId` | `ok`、`stopped`。未命中活动轮返回 false |
| `GET /threads/{threadId}/requests/{requestId}` | 仅当前请求 | `turnId`、`requestId`、`kind`、`tool`、`target`、`preview`、`questions`、`reviewable` |
| `POST /threads/{threadId}/respond` | `turnId`、`requestId`、`action`、可选 `answers` | `ok`。批准操作之后还需等待工具本身的结果 |
| `GET /events?since=<cursor>` | 可选 `Last-Event-ID` 头优先于查询参数 | SSE 心跳间隔 15 秒，单次发送超时 10 秒 |

每个 Bot 含 `id/name/color/description/threadId`、分页字段、`busy` 和 `activeTurn`。空闲时后者为 null。忙碌时含 `turnId/status/itemId/partialText/pendingDecision`。`pendingDecision` 为卡片摘要，详情只通过请求接口读取。

消息必含 `id/seq/role/kind/at/text/turnId`。`at` 为 Unix 毫秒，`seq` 用于历史顺序。消息角色为 `user` 或 `bot`，类型为 `text/activity/approval/notice`。按需附带 `sendId/replyToId/replyExcerpt/itemId/requestId/status`。回复和活动卡片的 `itemId` 仅用于渲染关联。消息序号与事件游标不可互换。

`action` 接受 `approve`、`deny` 或 `answer`。仅问答使用 `answer`，按问题顺序传 `answers`。例如第一题单选、第二题多选时可以传 `["A", ["红", "蓝"]]`。单选也支持文字输入。`reviewable=false` 时只允许 `deny`。客户端不可传入工作目录、模型输入、权限覆盖或 session ID。

## 命令分流

网页根据[命令目录](chat.md#网页命令)选择入口，服务端独立校验。浏览器只向当前选中的线程发送请求。选中其他线程后，旧线程的请求会被拒绝。

- `/theme`、`/vim`、`/exit` 在页面处理。`/export` 读历史分页后在本地生成文件。`/stop` 调用 `interrupt`。
- `/init`、`/compact [重点]`、`/goal 目标`、`/goal run` 和已注册工作流走 `messages`，复用发送回执和单轮执行。不能附带引用。`//` 转义为普通消息的起始斜杠。
- 查询和控制走 `commands`。面板正文不写入聊天消息或 SSE。执行中的 `/steer` 必须指定匹配的 `turnId`。`/btw` 可与当前轮并行，最多等待 60 秒，同时只允许一个临时提问。控制请求不会自动重试。
- 对 `/undo`、`/rewind`、`/recovery` 返回预览时，用户核对后用原始 `text` 和一次性 `confirmation` 再次提交。确认限 60 秒，绑定当前线程、命令、操作目标和预览。预览变化或版本冲突时应重新检查文件。
- 无效命令返回 422 `invalid_command`，忙碌、操作失败或确认过期分别返回 409 `thread_busy`、`command_failed`、`review_expired`。

## 快照与重连

`hello` 帧含 `serverId`、`cursor` 和 `resumed`。游标格式为 `实例ID:事件序号`。后续每帧的 SSE `id` 与 JSON `cursor` 一致，执行事件的 `eventId` 也使用该值。

- `resumed=false` 时先缓存后续帧，读取同实例的 `/bots`，再应用序号严格大于快照游标的帧。新实例、游标无效或已过期都会走这条路径。
- `resumed=true` 时按最后实际应用的位置继续。`hello.cursor` 代表服务端当前进度，不可直接写入客户端已消费位置。
- 共享缓冲最多保留 500 帧且不超过 8,000,000 字节。慢消费者被覆盖后结束连接。客户端发现跳号或格式异常时放弃游标重新取快照。

| `kind` | 内容 |
| --- | --- |
| `message` / `message.patch` | `threadId` 和完整 `message`，追加或按消息 ID 更新 |
| `thread.changed` | 新建、切换、重命名时携带当前 `threadId`。所有标签页放弃旧游标，重新订阅并读取快照 |
| `turn` | `threadId/turnId/status/activeTurn`，终态的 `activeTurn` 为 null |
| `runtime` | `event` 含 `type/eventId/threadId/turnId/botId`，文本事件另有 `itemId`。支持 `turn.started`、`content.delta`、`item.discarded`、`item.completed`、`turn.completed` |
| `unavailable` | 持久化失败，需重启服务检查本地记录 |

`content.delta` 只含助手文本增量。`item.completed` 携带最终文本，随后由同一 `itemId` 的消息接替。渲染器的 `turn.completed` 表示流结束，具体执行结果看 `turn.status` 和最终消息，可能是 `completed/paused/needs_input/blocked/failed/cancelled/interrupted`。

## 错误

响应采用 `{"error":{"code":"thread_busy","message":"…"}}`。401 表示需要重新建立本机会话，403 表示来源或写入头不合法，404 表示找不到 Bot 或线程。409 包括 `thread_busy`、`send_id_conflict`、`session_locked`、`session_recovery_required`、`decision_expired`。422 表示请求参数、引用或答复无效。503 包括 `provider_not_configured` 和 `execution_unavailable`。收到明确拒绝后，先处理原因。仅当投递结果未知时用相同 `sendId` 重发同一内容。

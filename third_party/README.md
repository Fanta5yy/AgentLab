# AgentLab Web 第三方来源

前端选取自 [OpenMausBot](https://github.com/milind-soni/OpenMausBot/tree/04312921c9d87c48277b1946d297f673e4defbf3) 的开源 Web 客户端，固定版本为 `04312921c9d87c48277b1946d297f673e4defbf3`。Copyright 2026 Milind Soni and OpenMausBot contributors。原代码保留 Apache-2.0 许可，参见 [LICENSE](openmausbot/LICENSE)、[NOTICE](openmausbot/NOTICE) 与[上游许可说明原件](openmausbot/LICENSING.md)。说明原件中的链接与完整组件清单指向上游项目，包含本次未迁入的内容。

## 迁入范围与修改

路径以 AgentLab 的 `frontend/` 为根。除下表标注的路径转换外，上游同名源码保持原有目录关系。

| 上游位置 | AgentLab 使用方式 |
| --- | --- |
| `src/state/app-store.ts`、`live-reply.ts` 与相关测试 | 复用批量刷新、流式文本合并与订阅。裁剪测试中的引擎字段，单独定义 UI 所需的事件类型 |
| `src/lib/`、`src/hooks/` | 复用流式分块、节奏、滚动跟随、列表编辑、代码语言、菜单和相应测试。简化提及、复制、滚动恢复与偏好存储 |
| `src/components/`、`src/styles.css` | 保留侧栏拖拽、菜单、复制反馈等组件。裁剪头像、气泡、输入区、Markdown、代码块和明暗色样式，重新组织会话与房间视图 |
| `src/state/store.tsx`、`optimistic-send.ts` | 在 `store.ts` 中实现私聊状态归并。保留乐观气泡、`sendArrived` 与 `sendReconciled`，缩短本机重试间隔，移除分支逻辑 |
| `src/components/ComposerFailedSends.tsx`、`Composer.tsx`、`CancelledTurnRow.tsx` | 沿用失败行、重试、停止按钮与取消提示样式，移除云端身份和附件，接入本地轮次 |
| `src/components/SlashCommandMenu.tsx`、`src/lib/composer-commands.ts` | 复用输入框命令列表、动效与选中交互，适配本地命令、别名和 Skill。AgentLab 自行实现菜单数据、命令分流、结果面板和 Vim 按键 |
| `src/components/ApprovalCard.tsx`、`QuestionCard.tsx`、`ToolActivity.tsx` | 参考单次审批、问题和工具状态的交互，在 AgentLab 的卡片组件中适配本机请求协议 |
| `shared/`、`packages/phone-protocol/src/mention-boundary.ts` | 保留文本辅助函数和提及边界。将 `skill-command.ts` 的代码掩码抽至 `shared/blank-code.ts`，裁剪取消判断 |

服务端参考 `server/routes/bot-messages.ts`、`server/send-idempotency.ts`、`server/host/sse-replay.ts`、`server/sse-fanout.ts` 的消息、去重和重放设计。前端参考 `src/lib/live-events.ts`、`src/state/first-snapshot.ts` 的连接顺序。AgentLab 自行实现页面入口、品牌图标、语言字典、样例工作区、网络连接、Python 服务与构建配置。没有迁入企业目录、桌面桥、上游服务端或上游品牌素材。按上游 NOTICE，流式回复、Markdown 分块和滚动跟随等代码还涉及 T3 Code，Copyright 2026 T3 Tools Inc.，附 [MIT 许可](openmausbot/third_party/t3-code/LICENSE)。

构建会把本目录的说明和许可复制到 Web 产物的 `third_party/`。依赖包版本见 `frontend/pnpm-lock.yaml`，Vite 收集的打包依赖许可见构建产物中的 `third_party/dependencies.md`。Geist、Geist Mono 和 Inter 的字体许可随产物放在 `third_party/fonts/`。

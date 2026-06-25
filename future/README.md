# AgentLab 未实现能力路线

这个目录只记录当前项目还没有实现的能力。它和 `notes/` 的区别是：

- `notes/` 解释已经存在的架构和设计；
- `future/` 记录后续要补的产品能力、技术债和实现边界。

当前重点路线：

## TUI 后续能力

- Streaming：provider streaming adapter、`assistant_delta` 实时渲染、运行中 token/cost/context 更新。
- 取消运行：`Ctrl+C` 目前是 UI 级 task cancel，占位事件已存在；后续需要 provider 请求取消和 tool process cancel。
- Transcript mode：`Ctrl+O` 进入只读浏览，支持搜索、复制友好视图、跳转上/下一条 user/assistant/tool block。
- Command palette：在 slash command 基础上增加更完整的过滤、参数提示、历史命令和命令说明。
- Tool step 操作：复制命令、复制 diff、复制结果、展开/折叠全部、show more 长输出。
- Statusline：支持外部脚本或配置化模板，填充 context、cost、duration、token 和 rate limit。
- Theme：提供可配置主题，不只依赖 Textual 默认颜色。

## Agent 能力后续路线

- 真实 undo：checkpoint 保存旧文件内容，`/rewind` 能恢复文件状态。
- MCP：工具发现、连接状态、错误展示和 TUI 中的 MCP source 标识。
- Hooks：`session_start`、`pre_tool_use`、`post_tool_use`、`session_end` 的配置、执行结果和 TUI 展示。
- Subagents：后台任务、专用 agent、任务状态和 transcript 中的来源标识。
- Context compaction：`/compact` 真正压缩上下文，并在 transcript 中保留摘要。

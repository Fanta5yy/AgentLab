# AgentLab 未实现能力路线

这个目录只记录当前项目还没有实现的能力。它和 `notes/` 的区别是：

- `notes/` 解释已经存在的架构和设计；
- `future/` 记录后续要补的产品能力、技术债和实现边界。

当前重点路线：

## TUI 与交互

- Transcript mode：进入只读浏览态，支持搜索、复制友好视图、跳转上/下一条 user/assistant/tool block。
- Tool step 操作：复制命令、复制 diff、复制结果、展开/折叠全部、长输出 show more。
- Statusline：支持外部脚本或配置化模板，展示更细的 context、cost、duration、token 和 rate limit。
- Theme：提供可配置主题，不只依赖 Textual 默认颜色。

## Agent 能力

- MCP：工具发现、连接状态、错误展示和 TUI 中的 MCP source 标识。
- Hooks：`session_start`、`pre_tool_use`、`post_tool_use`、`session_end` 的配置、执行结果和 TUI 展示。
- Subagents：后台任务调度、任务状态和 transcript 中更完整的来源标识。
- 更完整的 undo/time travel：多 checkpoint 浏览、可视化历史和更细粒度的恢复体验。
- 更精细的 token/cost 预算和 provider 级 rate limit 统计。


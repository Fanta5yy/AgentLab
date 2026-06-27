# MCP 客户端设计

AgentLab 之前在 README 里把 MCP 写成“后续扩展入口”，但真实编码代理如果只能读本地文件，会少一类很重要的能力：到浏览器、GitHub、Linear、数据库文档这类外部系统里拿证据。MCP 的价值就是把这些外部能力变成统一协议，让 agent 不需要为每个服务单独写一套 SDK。

第一版没有追求“什么 MCP 都能自动执行”，而是先放在 plan mode。原因很现实：本地文件改错了可以靠 worktree sandbox 和 apply transaction 回滚，但 GitHub issue 创建了、浏览器按钮点了、远端记录删了，就不属于本地 sandbox 能兜住的范围。AgentLab 当前目标是学习和展示架构，所以先把 MCP 定位成“计划前的外部调研能力”，而不是“远端自动执行器”。

## 核心概念

MCP 配置文件是 workspace 下的 `.agentlab/mcp.json`。结构兼容 Claude 风格的 `mcpServers`：

```json
{
  "mcpServers": {
    "playwright": {
      "transport": "stdio",
      "command": "npx",
      "args": ["@playwright/mcp@latest"],
      "toolAllowlist": ["browser_navigate", "browser_snapshot"],
      "planSafeTools": ["browser_navigate", "browser_snapshot"]
    },
    "github": {
      "transport": "streamable_http",
      "url": "https://example.com/mcp",
      "headers": {
        "Authorization": "Bearer ${GITHUB_TOKEN}"
      },
      "toolAllowlist": ["search_repositories", "get_file_contents", "list_issues"]
    }
  }
}
```

关键字段：

- `transport`：`stdio` 或 `streamable_http`。前者适合本地 `npx` / `uvx` 启动的 server，后者适合远程 MCP endpoint。
- `command` / `args` / `env`：stdio server 的启动方式。
- `url` / `headers`：Streamable HTTP server 的连接方式。
- `toolAllowlist`：非空时只暴露名单内工具。
- `toolDenylist`：永远拒绝，优先级高于 allowlist。
- `planSafeTools`：项目显式声明哪些工具可用于 plan mode。

`${ENV_VAR}` 会从环境变量展开。缺失变量只记录变量名，例如 `GITHUB_TOKEN`，不会把真实 token 打进 transcript、README 或测试输出。

## 运行流程

MCP 不在 AgentLab 启动时立刻连接所有 server，而是 lazy connect：

```text
启动 TUI
  -> 读取 .agentlab/mcp.json
  -> ToolRegistry 只暴露 mcp_list_servers / mcp_list_tools / mcp_call_tool
模型处于 plan mode
  -> 调用 mcp_list_tools
  -> McpManager 连接 server、initialize、list_tools
  -> 缓存 plan-safe tools
下一轮模型调用
  -> ToolRegistry 把缓存工具暴露成 mcp__server__tool
  -> 模型直接调用 mcp__playwright__browser_snapshot
  -> ToolResult 回填给模型，用于继续调研或 propose_plan
```

这样设计有两个好处：

第一，外部服务不会拖慢每一轮模型调用。只有模型或用户真的需要 MCP 时才连接。

第二，工具 schema 是渐进发现的。Playwright/GitHub 这类 server 可能有很多工具，如果一启动就全部塞给模型，容易浪费上下文，也会让 plan mode 的工具列表变得很吵。

## 工具映射

AgentLab 暴露三类固定 MCP 工具：

- `mcp_list_servers`：查看配置和缓存状态。
- `mcp_list_tools`：发现或刷新 MCP 工具。
- `mcp_call_tool`：用 server 名和原始工具名调用 MCP。

发现之后，MCP 工具会变成 direct tool：

```text
playwright.browser_snapshot -> mcp__playwright__browser_snapshot
github.get_file_contents -> mcp__github__get_file_contents
```

direct tool 的好处是模型可以像调用本地 `read_file` 一样调用外部工具，不需要每次都手写 `{server, tool, arguments}`。但 direct tool 不是硬编码的，只有 discovery 成功并且通过权限筛选后才会出现。

MCP 返回值会统一压成 `ToolResult`：

- 文本 content 会直接给模型看。
- structured content 会转成 JSON 文本。
- metadata 里保留 `mcp_server`、`mcp_tool`、`mcp_direct_name`、`mcp_read_only`、`mcp_plan_safe`、`mcp_destructive`。
- 输出仍然受 AgentLab 的 `tool_output_limit` 限制，过长会截断。

## 权限边界

第一版 MCP 的核心规则很简单：只在 plan mode 可用。

非 plan 模式下，无论模型请求 `mcp_list_tools` 还是 `mcp__server__tool`，权限层都会直接 `DENY`。这样可以避免用户批准计划之后，模型在执行阶段顺手调用外部服务做副作用操作。

plan 模式下也不是所有 MCP 工具都能跑。工具必须满足至少一个条件：

- MCP server 返回的 tool annotation 里有 `readOnlyHint=true`。
- 项目配置把工具写进 `planSafeTools`。

如果工具被标记 destructive，或者不在 allowlist，或者命中 denylist，就不会作为 direct tool 暴露。即使模型绕过 schema 直接发起调用，工具实现也会二次检查 plan-safe，再返回 denied。

这个边界和 worktree sandbox 是互补关系。sandbox 解决本地文件写入落点，MCP 权限解决外部服务副作用。两者不能互相替代。

## TUI 入口

`/mcp` 显示 server 状态：

```text
MCP servers:
- playwright [enabled, stdio] cached_tools=2
- github [enabled, streamable_http] cached_tools=3
```

`/mcp refresh [server]` 会重新 discovery。`/mcp tools [server]` 会列出 direct tool name 和 plan-safe 标记，方便用户调试模型到底能看到哪些外部工具。

`/status` 和 `/doctor` 也会显示 MCP summary，不再是占位文案。

## 测试边界

当前测试重点放在不依赖真实外部服务的部分：

- 配置解析：stdio/http、allowlist、denylist、planSafeTools、环境变量展开和缺失变量 redaction。
- 工具系统：`mcp_list_tools`、direct tool schema、direct call、输出 metadata、非 plan-safe 拒绝。
- 权限：MCP 工具非 plan 拒绝，plan 下只允许 read-only/plan-safe。
- agent loop：plan mode 中先 discovery，再 direct call，最后 `propose_plan`。
- TUI：`/mcp`、`/mcp refresh`、`/mcp tools`、`/status`、`/doctor`。

没有在单元测试里启动真实 Playwright 或 GitHub MCP server，是为了让测试稳定、离线、没有真实账号副作用。真实 server 连接属于集成测试或手动验证范围。

## 限制和后续演进

当前 MCP 不默认注入 subagent。主 agent 的 plan mode 先具备外部调研能力；以后如果要让 research subagent 使用 MCP，可以把 MCP manager 传进 subagent registry，并继续沿用同一套 plan-safe 规则。

当前也不支持执行期 MCP 审批。后续可以把外部副作用分成几类，比如 browser read、browser click、GitHub write、database write，再给每类设计独立审批文案和 session remember key。但这需要比本地文件更细的风险解释，因为很多远端副作用不能靠本地 undo 回滚。

MCP tool schema 目前依赖 discovery cache。也就是说，模型第一轮通常要先调用 `mcp_list_tools`，下一轮才会看到 direct tools。这是刻意选择的渐进发现，而不是遗漏。

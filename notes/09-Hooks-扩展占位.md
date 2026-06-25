# Hooks 扩展占位

`agentlab/hooks.py` 当前是扩展协议占位，还没有接入 agent loop 或 TUI。之所以单独保留这个模块，是为了给后续生命周期扩展预留稳定边界。

## 当前定义

`HookContext` 目前包含：

- `cwd`
- `session_id`

`AgentHook` 协议声明了四个异步方法：

- `session_start()`
- `pre_tool_use()`
- `post_tool_use()`
- `session_end()`

这些方法表达的是生命周期语义，而不是具体实现。

## 为什么现在只做协议

Hooks 一旦接入主链路，就会影响权限、安全和副作用顺序。当前 MVP 还没有真实插件系统或外部 hook runner，因此先保留协议可以说明设计方向，但不提前引入未验证的复杂度。

这也避免了一个常见问题：为了“可扩展”过早做框架，最后主链路还没稳定，扩展点反而成为维护负担。

## 未来接入位置

比较自然的接入点：

```text
AgentLabApp 创建 session 后 -> session_start
CodingAgent 处理工具前 -> pre_tool_use
工具执行完成后 -> post_tool_use
App 退出或 session 结束 -> session_end
```

其中 `pre_tool_use` 必须和权限策略关系清晰。建议保持权限判断仍由 `permissions.py` 决定，hook 只能观察或附加策略，不能绕过路径保护。

## 当前状态

截至当前代码，hooks 没有被调用，也没有测试覆盖真实执行路径。因此它应被视为“设计占位”，不是已完成能力。

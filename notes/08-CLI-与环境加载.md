# CLI 与环境加载

CLI 入口位于 `agentlab/cli.py`，环境变量加载位于 `agentlab/env.py`。这两个模块都刻意保持轻量：CLI 只负责启动参数，环境模块只负责 `.env` 搜索和加载。

## CLI 职责

`agentlab` 命令使用 Typer 定义，默认不需要子命令，直接启动 TUI。

当前参数：

- `--cwd`：workspace 根目录，只允许存在的目录。
- `--model` / `-m`：模型名，默认来自 `DEFAULT_MODEL`。
- `--permission-mode`：初始权限模式。
- `--resume`：恢复指定 session id。
- `--debug`：在 transcript 中显示更多 provider/tool 调试信息。

解析完参数后，CLI 只实例化 `AgentLabApp(...).run()`。它不创建 provider、不执行工具、不处理权限。

## 为什么 CLI 不放业务逻辑

终端代理后续可能会有多种入口：fullscreen TUI、非交互命令、测试 harness 或未来 API。把业务逻辑留在 `core`、`tools`、`permissions` 中，可以避免每个入口复制一套规则。

## 环境加载顺序

`load_agentlab_env(cwd)` 会按顺序尝试：

1. 当前 workspace 下的 `.env`。
2. AgentLab 项目根目录下的 `.env`。

加载时使用 `override=False`，不会覆盖已经导出的环境变量。

这个设计兼顾两种场景：

- 使用 AgentLab 操作其他项目时，每个 workspace 可以有自己的 `.env`。
- 开发 AgentLab 本身时，也可以在项目根目录放本地调试 key。

## 安全注意

`.env` 只用于本地加载，不应提交。文档、测试和日志都不应输出真实 API key。

Provider 只检查 `DEEPSEEK_API_KEY` 是否存在；错误信息不会包含 key 内容。

## 测试重点

`tests/test_env.py` 覆盖：

- workspace `.env` 能加载 key。
- 已存在的环境变量不会被 `.env` 覆盖。

CLI 参数变化后应额外运行：

```bash
uv run agentlab --help
```

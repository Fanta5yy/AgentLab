# AgentLab

AgentLab 是一个用 Python 实现的终端编码代理。它参考 Claude Code 公开可观察的交互方式，但不复制、兼容或声称使用 Claude Code 的内部实现。

这个项目的定位是学习型和展示型：代码规模足够小，可以完整讲清楚 agent loop、工具系统、权限控制和 TUI 渲染；架构又保留了 provider、tool、session、hooks 和未来 MCP 风格扩展的边界。

## 当前能力

- Textual 终端界面：结构化 run block、可折叠 tool step、状态栏、输入框和快捷键。
- DeepSeek provider：通过 OpenAI-compatible SDK 调用模型。
- Agent loop：模型回复、工具调用、权限判断、工具执行、结果回填上下文。
- 内置工具：`read_file`、`list_dir`、`search_text`、`edit_file`、`write_file`、`run_shell`。
- 内联审批：需要用户确认的工具调用直接显示在 transcript 中，支持按钮和 `y` / `n` / `Esc`。
- Diff 预览：`write_file` 和 `edit_file` 审批前展示只读 unified diff。
- 权限模式：`default`、`acceptEdits`、`plan`、`auto`，以及启动时可用的 `bypassPermissions`。
- 会话持久化：JSONL session 保存在 `.agentlab/sessions`，支持恢复历史对话和结构化 UI 事件。
- 快速输入：`!cmd` 运行 shell 命令，`@path` 将文件内容注入 prompt。

## 安装和运行

安装依赖：

```bash
uv sync --extra dev
```

配置 DeepSeek API key：

```bash
export DEEPSEEK_API_KEY="..."
```

启动：

```bash
uv run agentlab
```

常用启动参数：

```bash
uv run agentlab --cwd .
uv run agentlab --model deepseek-v4-flash
uv run agentlab --permission-mode default
uv run agentlab --resume SESSION_ID
uv run agentlab --debug
```

查看 CLI 帮助：

```bash
uv run agentlab --help
```

## TUI 使用方式

普通输入会发送给 agent：

```text
帮我解释这个项目的 agent loop
```

Slash commands 由本地 TUI 处理：

```text
/help
/mode plan
/mode next
/model deepseek-v4-pro
/sessions
/resume SESSION_ID
/clear
/init
/exit
```

快速 shell 命令：

```text
!pytest
!git status
```

文件引用：

```text
帮我解释 @agentlab/core/agent.py
```

快捷键：

- `Shift+Tab`：循环权限模式。
- `Alt+M`：备用权限模式切换。
- `y`：批准当前内联审批。
- `n` 或 `Esc`：拒绝当前内联审批。
- `Ctrl+C`：退出。

## 权限模式

- `default`：读文件、列目录、搜索可以直接执行；写文件和 shell 命令需要确认。
- `acceptEdits`：工作区内普通文件编辑自动批准；普通 shell 命令仍按风险判断。
- `plan`：只暴露只读工具，写入和 shell 被拒绝。
- `auto`：低风险写入和安全 shell 命令可自动执行；高风险命令仍会拒绝或询问。
- `bypassPermissions`：仅允许启动时指定，主要用于本地实验。

所有工具参数都通过 Pydantic 校验。文件路径必须位于当前 workspace 内。`.git`、`.agentlab`、`.env*`、私钥和 key 文件不会被自动批准编辑。

## 架构

```text
agentlab/
  cli.py               Typer 入口
  core/
    agent.py           agent loop 和工具调用编排
    diff_preview.py    写文件类工具的只读 diff 预览
  tui/
    app.py             Textual UI、结构化 transcript、内联审批
    models.py          TUI view model
  providers/           模型 provider 抽象和 DeepSeek 实现
  tools/               工具注册表和内置工具
  permissions.py       权限模式、shell 风险分类、路径保护
  session.py           JSONL session 和 checkpoint 元数据
  hooks.py             后续扩展用 hook 协议占位
```

核心边界：

- `LLMProvider.complete()` 负责把 provider 响应归一化为文本和 tool calls。
- `CodingAgent` 负责模型循环、权限判断、结构化事件发送和工具结果回填。
- `ToolRegistry` 负责工具 schema、参数校验和执行分发。
- TUI 只处理交互展示：输入、模式切换、审批、diff 展示和 transcript 更新。

## 结构化 TUI 事件

一次工具调用会被拆成可展示的生命周期事件：

```text
model_start
tool_requested
approval_requested
tool_started
tool_finished
assistant_message
```

每个事件都携带 `run_id`，工具事件携带 `tool_call_id`。TUI 根据这些 id 更新同一个 run block 中的具体 tool step，而不是不断追加不可更新的日志。

`write_file` 和 `edit_file` 会在审批前生成 diff preview。这个预览只读取文件并计算差异，不执行写入；真正的副作用仍由工具系统在审批通过后执行。

## 开发

运行测试：

```bash
uv run pytest -q
```

验证 CLI：

```bash
uv run agentlab --help
```

当前测试覆盖：

- 权限模式和路径保护。
- 工具参数校验和文件工具行为。
- agent loop 的多轮工具调用、审批和拒绝路径。
- diff preview 的新建、覆盖、替换和失败场景。
- TUI 的 prompt 提交、模式切换、内联审批、diff 状态和 `/clear`。

## 后续路线

- 真实 undo：checkpoint 记录旧文件内容并支持 `/undo`。
- 流式输出：provider streaming、TUI 实时更新和运行中取消。
- Provider registry：OpenAI、Anthropic、Ollama 等 provider 可注册切换。
- Patch 工具：支持结构化 patch、hash 校验和审批前预览。
- Hooks：`session_start`、`pre_tool_use`、`post_tool_use`、`session_end`。
- MCP 风格工具扩展和专用 subagents。

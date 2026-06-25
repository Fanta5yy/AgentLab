# Provider 抽象

Provider 模块位于 `agentlab/providers/`。它把不同模型服务的私有响应格式归一化为 agent loop 需要的最小接口。

## 核心接口

`LLMProvider.complete()` 接收：

- `messages`：chat history。
- `tools`：工具 schema。
- `model`：模型名。

返回 `ProviderResponse`：

- `content`：assistant 文本。
- `tool_calls`：归一化后的工具调用列表。
- `raw`：原始响应，便于调试或后续扩展。

`CodingAgent` 只依赖这个接口，因此 provider 差异不会泄漏进 agent loop。

## ToolCall 归一化

不同 provider 对 tool call 的字段名、参数字符串和错误形式可能不同。AgentLab 统一成：

```python
ToolCall(id: str, name: str, arguments: dict)
```

DeepSeek 当前使用 OpenAI-compatible SDK，tool arguments 是 JSON 字符串。解析失败时不会直接抛异常，而是转成：

```python
{"_invalid_json": "..."}
```

agent loop 检测到 `_invalid_json` 后返回工具错误，让模型可以收到错误并继续修正，而不是让整轮运行崩溃。

## DeepSeekProvider

`DeepSeekProvider`：

- 调用 `load_agentlab_env()` 加载 `.env`。
- 从参数或 `DEEPSEEK_API_KEY` 读取 key。
- 使用 `AsyncOpenAI(api_key=..., base_url=...)`。
- 有工具时设置 `tools` 和 `tool_choice="auto"`。

默认 base URL 和默认模型在 `agentlab/config.py` 中定义。

## 为什么现在不是 provider registry

目前只有 DeepSeek 一个 provider，所以直接在 TUI 中创建 `DeepSeekProvider()` 足够简单。README 的路线图里提到 provider registry，但当前还没实现。

等接入 OpenAI、Anthropic、Ollama 等多 provider 时，适合新增 registry 或 factory，把 CLI 参数、provider 名称、模型默认值和鉴权要求集中管理。

## 测试方式

主链路测试不依赖真实 DeepSeek，而是使用 `tests/conftest.py` 里的 fake provider。这样可以稳定覆盖：

- 普通 assistant 回复。
- 多轮 tool call。
- 无效工具参数和权限分支。

真实 provider 的集成测试目前没有落地，主要原因是需要真实 API key 和网络环境。

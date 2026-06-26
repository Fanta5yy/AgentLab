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
- `usage`：provider 返回的 token 用量，若 provider 没给则为空。

`CodingAgent` 只依赖这个接口，因此 provider 差异不会泄漏进 agent loop。

Provider 还可以选择实现几个上下文管理扩展点：

- `model_context_profile(model, run_config)`：返回 provider 最大窗口、AgentLab 有效窗口、最大输出和 tokenizer 信息。
- `count_tokens(messages, model)`：未来接入 provider 精确 tokenizer；默认返回 `None`，核心层使用本地估算。
- `context_management_request(run_config)`：返回 provider-specific 请求字段，例如未来 OpenAI Responses 的 server-side compaction 配置。
- `compact_context(messages, model, focus, run_config)`：执行 provider-native 手动压缩，返回 `ProviderCompaction`。默认返回 `None`，agent loop 会回退到本地结构化摘要。

`ProviderCompaction` 包含压缩后的 `messages`、人类可读 `summary`、可选 usage、provider items 和 opaque state。opaque state 会原样写入 session 的 `compaction` event，原因是不同 provider 对压缩 item 的语义不一致，核心层不应该解析或改写它。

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
- `deepseek-v4*` profile 记录 provider 最大 `1_000_000 tokens`、默认有效窗口 `200_000 tokens`、最大输出 `384_000 tokens`。
- 有工具时设置 `tools` 和 `tool_choice="auto"`。
- 当前不提供原生 compaction，因此走模型生成摘要或 `ContextManager` 的本地结构化摘要 fallback。

默认 base URL 和默认模型在 `agentlab/config.py` 中定义。

## 为什么现在不是 provider registry

目前只有 DeepSeek 一个 provider，所以直接在 TUI 中创建 `DeepSeekProvider()` 足够简单。README 的路线图里提到 provider registry，但当前还没实现。

等接入 OpenAI、Anthropic、Ollama 等多 provider 时，适合新增 registry 或 factory，把 CLI 参数、provider 名称、模型默认值和鉴权要求集中管理。

OpenAI Responses 和 Anthropic context editing 的接入点应留在 provider 层：前者可以在请求里加入 server-side compaction 配置，并在手动 compact 时保存 Responses API 返回的 opaque compaction item；后者可以在请求 payload 中加入 thinking/tool result clearing 或 server-side compaction。agent loop 只消费统一后的 `ProviderCompaction`，不解析 provider 私有状态。

## 测试方式

主链路测试不依赖真实 DeepSeek，而是使用 `tests/conftest.py` 里的 fake provider。这样可以稳定覆盖：

- 普通 assistant 回复。
- 多轮 tool call。
- 无效工具参数和权限分支。
- DeepSeek v4 profile 的 provider max/effective window。
- provider-native compaction hook 被调用后，opaque state 会进入 session。

真实 provider 的集成测试目前没有落地，主要原因是需要真实 API key 和网络环境。

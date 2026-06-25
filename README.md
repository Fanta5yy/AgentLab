# AgentLab

AgentLab is a Python terminal coding agent inspired by the public, observable workflow of Claude Code. It is designed as a resume-grade learning project: small enough to understand deeply, but structured so providers, tools, permissions, hooks, and future MCP-style integrations can grow without rewriting the core.

It does not copy or claim compatibility with Claude Code internals.

## MVP features

- Terminal TUI with transcript, prompt box, status bar, and footer shortcuts.
- DeepSeek provider through the OpenAI-compatible SDK.
- Agentic loop with model tool calls and local tool execution.
- Built-in tools: `read_file`, `list_dir`, `search_text`, `edit_file`, `write_file`, `run_shell`.
- Permission modes: `default`, `acceptEdits`, `plan`, `auto`, plus startup-only `bypassPermissions`.
- `Shift+Tab` or `Alt+M` cycles `default -> acceptEdits -> plan -> auto`.
- Slash commands: `/help`, `/mode`, `/model`, `/clear`, `/resume`, `/sessions`, `/init`, `/exit`.
- Quick input: `!pytest` runs a shell command, `@README.md` injects file content into the prompt.
- JSONL session persistence under `.agentlab/sessions`.

## Install

```bash
uv sync --extra dev
```

Set your DeepSeek API key:

```bash
export DEEPSEEK_API_KEY="..."
```

Run AgentLab:

```bash
uv run agentlab
```

Useful startup options:

```bash
uv run agentlab --cwd . --model deepseek-v4-flash --permission-mode default
uv run agentlab --resume SESSION_ID
uv run agentlab --debug
```

Switch models at startup or inside the TUI:

```bash
uv run agentlab --model deepseek-v4-pro
```

Inside the TUI:

```text
/model deepseek-v4-pro
/mode plan
/mode next
```

## Permission modes

- `default`: read/search tools run immediately; writes and shell commands ask first.
- `acceptEdits`: workspace edits are approved automatically; normal shell commands still ask; safe shell reads can run.
- `plan`: only read-only tools are exposed to the model, and writes/shell are denied.
- `auto`: low-risk writes and safe shell commands can run automatically; risky commands still ask.
- `bypassPermissions`: available at startup for experiments, but workspace path guards still apply.

All tool arguments are validated locally with Pydantic. File paths are resolved under the selected workspace. Sensitive paths such as `.git`, `.agentlab`, `.env*`, private keys, and key files are never auto-approved for edits.

## Architecture

```text
agentlab/
  cli.py              Typer entrypoint
  tui/                Textual app, status bar, approval modal
  core/agent.py       Agentic loop and tool-call orchestration
  providers/          LLM provider abstraction and DeepSeek adapter
  tools/              Tool registry and built-in workspace tools
  permissions.py      Permission modes, shell classification, path guards
  session.py          JSONL sessions and checkpoints
  hooks.py            Hook protocol placeholders for future extensions
```

The core abstractions are intentionally small:

- `LLMProvider.complete(messages, tools, model)` returns normalized assistant content plus tool calls.
- `ToolRegistry` exposes JSON schemas and validates tool arguments before execution.
- `CodingAgent` owns the loop: ask model, execute approved tools, append results, repeat.
- TUI code handles human interaction only: prompt entry, mode switching, approval, and rendering.

## Development

Run tests:

```bash
uv run pytest
```

Run a quick smoke command:

```bash
uv run agentlab --help
```

## Roadmap

- Real undo from checkpoints.
- Anthropic, OpenAI, and Ollama providers.
- MCP server/client integration through the existing tool registry.
- Hooks loaded from project config.
- Subagents for review, test generation, and research.
- Richer transcript viewer and compact/fullscreen rendering modes.


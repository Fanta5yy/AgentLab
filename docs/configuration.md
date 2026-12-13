# 模型、配置与权限

这些选项用于运行 Harness。仅启动本地 Web 服务无须设置模型密钥，端口见[开发指南](development.md)。

## 首次使用

首次启动不需要编辑 `.env`：`/model` 会打开带搜索框的全局模型选择器，空搜索显示当前、收藏和最近使用的模型；输入时同时匹配模型 ID、官方 provider 与自定义连接名称。每项都会显示来源，例如 `Official OpenAI` 或 `Custom OpenRouter`。`/providers` 管理 OpenAI、DeepSeek 和多个自定义 Responses 连接；每个连接独立保存名称、Base URL、API key 和模型目录。API key 输入框会明文显示，方便粘贴和核对；保存后仍只写入 `~/.agentlab/credentials.json`（0600），不会写入 session transcript、日志或 session metadata。OpenAI 使用 Platform API key，不读取 Codex/ChatGPT 登录态；默认模型是 `gpt-5.6-terra`。

`.env` 仍支持放在工作区根目录、AgentLab 源码根目录或 `~/.agentlab/.env`，但只作为 CI/旧脚本 fallback；交互式配置优先使用用户级凭据库。

## 托管模式

`agentlab-server --workspace /path/to/project` 将当前服务绑定到一个已存在的目录。私聊使用下述托管配置，浏览器不能传入路径、模型连接、凭据、权限模式或 session ID。默认审批等待 600 秒，超时拒绝本次操作。缺少模型配置时发送返回 `provider_not_configured`。用终端 `/providers` 配置后重启服务。已绑定的会话沿用恢复出的模型选择，切换终端默认模型不会强行改写旧会话。

网页的 `/providers` 只显示当前连接状态。`/model` 限于当前连接的模型目录，`/effort` 限于模型支持的选项。选择保存在当前托管会话，不修改全局偏好、密钥库或其他对话。网页命令与独立终端的差别见[命令说明](chat.md#网页命令)。

[托管会话](execution.md)使用宿主已授权的目录，初始权限为 `default`，未完成的计划恢复到 `plan`。工作区设置仍走现有信任检查，批准一次操作不会自动授予项目信任。原有权限规则允许的操作可以执行，默认无人处理的审批会被拒绝。

读取模型密钥时仍优先使用用户已保存的连接凭据。允许回退到环境的连接依次查找已导出变量、工作区、源码根目录和用户目录的 `.env`。托管运行时在打开时读取独立快照，不将 dotenv 的值写回 `os.environ`。修改 dotenv 后需重新打开会话。独立终端保留原来的进程加载方式。用户凭据库和进程本身仍然共享。

## 配置

| 环境变量 | 说明 |
|---|---|
| `OPENAI_API_KEY` | OpenAI Platform API Key；交互式配置优先存入用户级凭据库 |
| `DEEPSEEK_API_KEY` | DeepSeek API Key；交互式配置优先存入用户级凭据库 |
| `AGENTLAB_CUSTOM_API_KEY` | 旧单 Custom 配置迁移或 CI 的 API Key fallback；新建命名连接通过 `/providers` 保存独立 key |
| `AGENTLAB_CUSTOM_BASE_URL` | 旧单 Custom 配置迁移或 CI 的 Base URL fallback；新建命名连接通过 `/providers` 保存独立 URL |

其余运行时行为（默认模型、上下文窗口、权限规则、Shell Sandbox 策略等）通过 CLI 参数和 `.agentlab/settings.json` 配置，详见 `--help` 输出与[权限模型](configuration.md#权限模型)一节。

Shell 相关配置示例：

```json
{
  "sandbox": {
    "enabled": true,
    "backend": "seatbelt",
    "filesystem": {
      "allowWrite": [],
      "denyWrite": [],
      "denyRead": [],
      "allowRead": []
    },
    "network": {
      "allowedDomains": [],
      "deniedDomains": [],
      "allowedPorts": [80, 443]
    }
  },
  "web": {
    "fetch": {
      "deniedDomains": ["private.example.com"]
    }
  },
  "permissions": {
    "defaultMode": "auto",
    "autoReview": { "model": "your-review-model" }
  },
  "shell": {
    "defaultTimeoutMs": 120000,
    "maxTimeoutMs": 600000,
    "maxOutputChars": 30000,
    "backgroundOnTimeout": true,
    "environment": "safeSnapshot",
    "trustedBootstrap": false
  }
}
```

## 权限模型

权限判定全部集中在 `agentlab/security/permissions.py`，不会散落在各个工具实现里。用户可见的模式只有四种：

| 模式 | 行为 |
|---|---|
| `default` | 普通本地读取、网页搜索与抓取、沙箱内 workspace 写直接执行。Shell 联网、外部写和危险操作受额外策略约束 |
| `acceptEdits` | 与 `default` 相同；越界请求由用户审批 |
| `plan` | 只读探索、只读 Shell 和当前 Plan 文件写入直接执行；其他副作用直接阻止 |
| `auto` | 与 `acceptEdits` 使用相同 sandbox；只有越界且可审的请求才交给独立 Auto reviewer |

新会话默认使用 `auto`：常规开发操作在沙箱中直接执行，需要审批的动作交给独立模型替用户审核。用户级/可信项目的 `permissions.defaultMode` 可以覆盖默认值，显式 `--permission-mode` 优先；禁用 auto 的配置仍会令启动回退到 `default`。

审核器看到保留的用户请求、近期工具证据、完整调用和沙箱限制。可完整解析但不在静态分类表中的命令（例如 Maven 构建、简单脚本）也可送审，不能仅因“未知命令”就必然弹窗。版本探测直接按只读处理；语法错误、解析失败、超过 50 个子命令或命令超过审核展示上限仍保守阻止或转人工。审核批准只授权当前调用，且不解除沙箱；高风险、外部写入、破坏性 Git/MCP、显式 `ask` 和审核器故障仍可能需要人工。业务选项的 `AskUserQuestion` 与安全审批是两种独立交互，auto 只在真正阻塞执行时询问业务选择。

`Shift+Tab` 固定在 `default → acceptEdits → plan → auto` 之间循环。离开 plan 会把未批准草稿记为 `suspended`，保留文件但停止注入“Plan mode is active”；重新进入 plan 可继续该草稿。多题问答的数字始终从业务选项开始，Enter 确认当前选项并进入下一题，自定义答案逐题保留，最后一题完成后才返回 agent。

非交互运行可使用审批策略 `never`：sandbox 内动作照常执行，需要升级的操作直接拒绝，不弹 UI。旧 `dontAsk` 配置会在加载时归一化为 `acceptEdits + never` 并给出迁移诊断。

Java/Maven 会自动使用受审核的域名代理和隔离 home；跨命令复用依赖时把 Maven 仓库显式放在工作区，例如 `.cache/maven`。源码回滚快照排除依赖缓存及有构建配置对应的 `target/build/dist`，避免打出大型 JAR 后每次启动都因快照预算而弹窗；普通大文件仍需完整回滚授权。开发服务须绑定回环地址。Shell 访问 `http://127.0.0.1:<port>` 需要审核该调用，批准后只开放对应本地端口；此授权不会开放 `web_fetch` 读取本地地址。

`--dangerously-skip-permissions` 不属于模式。它是显式危险启动参数，会在二次确认后关闭审批和 Shell sandbox，仅对本次 session 生效；managed settings 可以禁用它。它不应作为日常开发流程的一部分。

权限规则支持从以下位置加载并合并（不读取 `.claude` 目录，这是 AgentLab 自己的配置体系）：

```text
~/.agentlab/settings.json                 # 用户级
<workspace>/.agentlab/settings.json       # 项目级
<workspace>/.agentlab/settings.local.json # 项目本地（不建议提交）
managed-settings.json                     # 组织托管配置
```

用户级和 managed 设置可以完整生效。项目级与本地 settings 默认不可信：未 trust 时只能添加 `deny`/`ask`、切到 `plan`、关闭 auto 或危险 bypass、增加 filesystem deny 或 `sandbox.network.deniedDomains`；`allow`、Auto reviewer、filesystem allow 和联网放行等扩大权限的字段会被忽略并显示在 `/permissions`。普通本地读取本来就是广泛开放的，`additionalDirectories` 仅作为 legacy 字段读取并提示迁移，不再扩大 Shell cwd 或写入能力。即使项目已被信任，`sandbox.network.allowedPorts` 和 `shell.trustedBootstrap` 仍只能由用户级或 managed 设置开启；项目与 local 只可通过 `web.fetch.deniedDomains` 收紧抓取。TUI 只会信任“当前工作区 + Git 身份 + 两份 settings 摘要”的组合；settings 或 Git 身份变化后自动失效。CLI/headless 保持受限，不会替项目文件写入信任记录。

Bash 权限顺序固定为：硬安全边界/managed deny → 控制路径（`.agentlab`/`.mcp.json`/`.git` 内部）和危险命令（`rm -rf /`、`curl|sh`）→ `deny`/显式 `ask` → `allow`/本次授权/已批准域名 → mode 的 sandbox 内默认策略 → 人工或 Auto reviewer。凭据文件（`.env`、`~/.ssh` 等）读开放，泄密靠网络闸 + prompt 纪律。复合命令逐个子命令匹配，安全 wrapper 和环境变量前缀会按规则类型剥离；语法错误、解析失败或超过 50 个子命令不能由模型审核放行。Tree-sitter 不可用时，受限 legacy tokenizer 仍会处理无替换、无 heredoc 的平面常见命令及 `&&`/`||`/管道，所以搜索、测试和 `cd <workspace> && git status` 不会因为解析器短暂不可用而额外审批；超出该子集仍按 `unknown` 进入 review。`rm -rf /`、删除 home、远程脚本 pipe shell、直接写 `.git/*` 等 circuit breaker 不能被规则或 Auto reviewer 放行。`/doctor` 会报告主 parser 或 legacy 降级状态；不会自动安装依赖。

模型和子代理的 `Bash` 在 macOS 以外、或 `sandbox-exec` 不可用时一律 fail closed。Seatbelt backend 从声明式 `EffectiveSandboxPolicy` 编译 profile：当前默认广泛允许本地读取，包括凭据文件；AgentLab 控制目录的内容读取和写入仍受保护，也可以配置 `sandbox.filesystem.denyRead` 额外拒绝指定路径。凭据读开放不等于没有泄露风险，提示词纪律与网络闸不能视为完整的数据防泄漏保证。写入仍限 workspace、runtime 与用户精确授权的根；外部写入只能由用户批准精确文件或目录，Auto reviewer 无权授权。Shell 子进程不能直接连接外网，只能连接 AgentLab 的 loopback HTTP/HTTPS CONNECT 代理，并且只读取 `sandbox.network` 的显式规则；IP 字面量、localhost、私网/链路本地/非公网 DNS 结果均被拒绝，默认只允许 80/443，额外端口必须在用户级或 managed `sandbox.network.allowedPorts` 中显式列出。`deny` 始终优先。后台 job 遇到未预批准的动态 hostname 会直接拒绝，不在后台弹审批。

Auto reviewer 是一次独立 provider 调用，不复用主 Agent 推理；它只接收 `review_required` 的越界请求，并返回 `allow | deny | escalate`、风险等级、原因和仅当前调用有效的 `once` grant。宿主程序会把高风险、凭据、workspace 外写入、关闭 sandbox、破坏性 Git/MCP、发布或删除外部数据强制转人工或拒绝。超时、无效 JSON 和 provider 不可用时不执行：交互模式转人工，非交互模式拒绝。连续三次同类拒绝后停止自动重试并提示替代方案。

`safeSnapshot` 默认只持久化白名单环境变量，绝不保存或回放登录 shell 的 alias、function 与 `setopt`。只有用户级或 managed 明确设置 `shell.trustedBootstrap: true` 才会捕获并回放这类 bootstrap；`minimal` 仍可用。每次运行和后台 job 都会记录 backend 状态、有效网络策略与违规摘要。命令 exit 0 时，stderr 中的 Seatbelt 噪声仅作为 `partial` 诊断保留，不会伪装成失败；只有非零退出且有明确 Seatbelt 证据才是 `sandbox_blocked`。此时可按 `sandbox.allowUnsandboxedFallback` 最多重试一次：网络先扩展本次 sandbox 域名授权，关闭 sandbox 的回退只允许已证明只读、无网络、无敏感路径的本地命令；Auto reviewer 以外的风险均转人工或拒绝。`shell.interactiveStallMs`（默认 20000）会终止无输出且等待交互输入的后台任务，并标记为 `awaiting_input`。

`dangerouslyDisableSandbox` 已从模型可见的 Bash 参数中移除；遗留调用会明确拒绝，不能通过工具参数关闭边界。`!command` 复用同一 Bash runtime 并标记为 `user_direct`：Seatbelt 可用时，用户输入命令本身就是一次性授权，即使 AST 暂时无法分类，也不会再弹重复确认。硬拒绝、用户显式 `deny` / `ask` 规则、未授权网络 hostname、无 sandbox 和无法完整 rewind 的命令仍保留原有阻断或人工确认；这条直接命令规则也不会放宽模型或子代理 Bash 的权限。

## 网页搜索与抓取

两个工具直接调用 [DeepSeek 官方搜索与抓取 API](https://api-docs.deepseek.com/zh-cn/guides/search/)。在终端 `/providers` 保存官方 DeepSeek 密钥即可启用，也可以通过 `DEEPSEEK_API_KEY` 提供。凭据库优先。无密钥时两个工具都不出现在模型工具列表中。主模型可以用其他提供商，自定义模型地址和密钥不会传给网页工具。

| 工具 | 发送给 DeepSeek 的数据 | 返回给模型的内容 |
| --- | --- | --- |
| `web_search` | `POST /v1/tools/search`，提交 1～128 字符的公开查询词和条数，默认 8 条，最多 50 条，`need_content=false` | 标题、网址、时间和摘要。预览默认上限 1 万字符，`max_context_chars` 最多 5 万 |
| `web_fetch` | `POST /v1/tools/fetch`，提交一个公开 HTTP(S) 网址，移除片段，最长 8192 字符 | 标题和 Markdown 正文。会话保留完整结果，长文按上下文预算截取。指定 `prompt` 时可由当前对话模型提取要点 |

两个工具都按只读操作处理，Plan 模式也默认放行。无须先搜索才能抓取，也不逐域名审批。项目、用户或托管策略设置的 `permissions.deny` 和 `permissions.ask` 仍按普通读工具规则生效。要禁止使用这两个工具，可在 `settings.json` 的 `permissions.deny` 列表中加入 `"web_search"` 和 `"web_fetch"`。

- 抓取前检查网址、端口和拒绝列表。带用户名或密码的 URL、IP 字面量、localhost、单标签主机和本地域名会被拒绝。`web.fetch.deniedDomains` 与 `sandbox.network.deniedDomains` 对提交的目标域名生效。端口默认 80、443，可用 `sandbox.network.allowedPorts` 扩展。搜索结果也会过滤不符合条件的网址。
- AgentLab 只连接 `https://api.deepseek.com`，不会直接访问目标网页。目标站点的 DNS 解析、重定向和正文提取由 DeepSeek 处理，本机无法逐跳检查。不要把私密内容、带签名的网址或令牌放进查询词、路径或查询参数。网页内容只作为外部资料使用。
- 搜索超时 25 秒，抓取默认 30 秒，`timeout_seconds` 可设为 1～120 秒。单次响应最多 4 MiB。成功抓取的正文按工具实例缓存 15 分钟，总容量上限 50 MiB，读取缓存仍需通过权限和网址检查。失败不会自动转交其他服务或本机抓取。返回 401 时检查密钥，402 时检查余额，429 时稍后再试。
- 这两项独立 API 按成功且有结果的请求计费，详见[官方计费说明](https://api-docs.deepseek.com/zh-cn/guides/search/)。费用独立于模型用量。命中本机缓存不发起抓取，定向摘要可能产生模型费用。

旧的 `[web.search]`、`web.fetch.allowedDomains`、网页按域名授权和搜索结果临时授权已移除。`search_type`、`livecrawl` 和抓取 `format` 不再接受。通用 MCP 独立加载用户配置，旧搜索服务若仍保留在其他机器的 MCP 配置里，会被当作普通 MCP 服务。可以直接删除不再需要的条目。

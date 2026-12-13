# 本地开发与验证

[首页](../README.md) · [总体架构](architecture.md) · [接口](frontend.md) · [执行层评测](evals.md)

## 环境与启动

从仓库根目录执行。Python 最低版本为 3.11，使用 uv 管理。Web 使用 Node.js 和 `package.json` 中固定的 pnpm 版本。本轮验证环境为 Python 3.11、Node.js 26 和 pnpm 10.33.0。

```bash
uv sync --locked --extra dev --extra server
uv run --extra dev --extra server agentlab-server --workspace /path/to/project
```

另开终端。

```bash
cd frontend
pnpm install --frozen-lockfile
pnpm dev
```

打开 [Web 工作台](http://127.0.0.1:5188/) 或[开发样例](http://127.0.0.1:5188/preview.html)。两个进程分别用 Ctrl+C 停止。终端命令 `uv run agentlab` 可独立使用。只运行 Harness 时无须安装前端依赖或 server extra。

| 进程 | 默认地址 | 修改方式 |
| --- | --- | --- |
| Python 服务 | `127.0.0.1:8811` | 启动前在服务与前端两个终端都设置 `export AGENTLAB_SERVER_PORT=8812`，端口范围 1–65535 |
| Vite 开发 | `127.0.0.1:5188` | `pnpm dev --port 5189` |
| Vite 产物预览 | `127.0.0.1:4188` | 先构建，再运行 `pnpm preview --port 4189` |

请将示例路径替换为实际项目目录。服务只绑定一个工作区。省略 `--workspace` 即可复现原只读空工作区。开发服务器遇到端口占用会报错。不要把上游仓库的环境变量、密钥、桌面服务或用户数据复制到本项目。当前无远程访问认证，仅按本机模式运行。

## 检查服务

省略工作区的模式可直接检查三个只读接口。

```bash
curl -fsS http://127.0.0.1:8811/api/health
curl -fsS http://127.0.0.1:8811/api/bots
curl -N http://127.0.0.1:8811/api/events
```

第三条会保持连接，用 Ctrl+C 结束。三处 `serverId` 应一致。如果直连正常而浏览器显示断开，再访问 `http://127.0.0.1:5188/api/health` 检查代理与端口。`/openapi.json` 提供 HTTP 路由定义，SSE 帧格式见[启动协议](frontend.md#启动协议)。

指定工作区后先建立本机会话，再用同一 Cookie 查询或订阅。以下只读取当前 Bot 的身份和忙碌状态，不发起执行。

```bash
(
    jar=$(mktemp)
    trap 'rm -f "$jar"' EXIT
    base=http://127.0.0.1:8811/api
    curl -fsS -c "$jar" -H 'X-AgentLab: 1' -H 'Content-Type: application/json' -d '{}' "$base/session"
    curl -fsS -b "$jar" "$base/bots?messages=1" | python3 -c 'import json,sys; print([(b["id"], b["busy"]) for b in json.load(sys.stdin)["bots"]])'
)
```

请勿发出 Cookie、完整响应或个人 transcript。错误码、重放和会话约束见 [API 契约](api.md)。

## 验证命令

```bash
uv lock --check
uv run --extra server --extra dev pytest tests/server tests/test_architecture.py tests/runtime -q
uv run --extra server --extra dev pytest -q
uv run agentlab --help
```

使用 `server` 和 `dev` 两个 extra 运行完整回归。单独运行 Harness 测试时，缺少 Web 依赖会跳过服务接口测试。测试使用临时用户目录与模拟模型，不要求提供真实 API key。按改动选择 `tests/test_agent.py`、`tests/test_tools.py`、`tests/test_permissions.py`、`tests/test_web_tools.py`、`tests/test_env.py` 或 `tests/tui/` 缩短反馈周期。

网页工具测试使用临时凭据和模拟的 HTTP 传输，验证接口参数、来源、缓存、正文存档和取消。托管聊天测试检查免审批、多轮复用、重启恢复，以及公共消息是否隔离网页原文。常规回归无需连接 DeepSeek。

修改[托管执行](execution.md)时，先运行下列测试，再做全量回归。重点检查独立模式继续调度、托管模式不自行启动下一轮、审批与取消不会影响后续输入，以及关闭后能重新取得写锁。

```bash
uv run --extra dev --extra server pytest tests/runtime tests/server tests/test_architecture.py tests/tui/test_controllers.py -q
uv run --extra dev --extra server pytest tests/test_agent.py tests/test_tools.py tests/test_permissions.py tests/test_env.py tests/test_goal.py tests/test_task_scheduler.py tests/test_session.py tests/test_shell_runner.py -q
```

在 `frontend/` 下执行以下命令。

```bash
pnpm test
pnpm build
pnpm preview
```

`pnpm build` 先做 TypeScript 检查，再打包到 `frontend/dist/`，内含 `third_party/` 声明。生产预览仍需独立启动 Python 服务。当前 Python wheel 包含 Harness 和服务端代码，Web 静态文件独立构建。

## 浏览器验收

自动脚本需要本机 Node 能解析 `playwright` 且已安装 Chromium。可用 `NODE_PATH` 指向已有模块目录，`CHROMIUM_PATH` 指向浏览器可执行文件，不必把浏览器加入生产依赖。在仓库根目录执行。

```bash
(cd frontend && pnpm build)
uv run --extra dev --extra server python -m tests.browser.chat
```

脚本使用临时 HOME、项目和随机回环端口。模型由测试替身提供，真实运行 Python 平台、Harness、SQLite、Vite 开发服务和生产预览。覆盖中文流式、引用、刷新、停止、拒绝与批准受保护文件写入、移动端、命令补全、目标、Vim、主题、导出、切换对话和各标签页的草稿隔离。额外注入整段中文并立即结束，用 DOM 观察器确认同一回复出现多个递增长度，最终只留一条消息。脚本检查页面错误和外部请求，预览页不调用平台，不访问个人历史。

手工检查可按以下顺序进行。

1. 省略工作区时正式页显示空工作区，网络面板出现事件流和快照请求，无示例人物或发送按钮。
2. 保持页面打开，停止服务。页面显示断开，重启后自动恢复，快照实例 ID 随之变化。
3. 进入示例页并检查房间、私聊、搜索、拖动侧栏、深浅色、手机抽屉、引用、提及、代码与只读审批。演示期间没有 `/api` 请求，刷新后临时输入消失。
4. 在 [生产预览](http://127.0.0.1:4188/) 核对真实空态，检查 `dist/` 没有 `preview.html` 和样例对话，许可文件随产物保留。
5. 指定空临时工作区，确认正式页只有 AgentLab。配置模型后发送一句限定短答的消息，核对同一用户气泡只出现一次。模型可能计费。流中途刷新，等待答复时刷新，停止后检查下一轮仍可用。
6. 重启后确认历史仍在。消息超过 50 条时向前翻页，检查锚点没有跳回底部。需要重现丢失回执、决策超时或数据库提交失败时，使用 `tests/server/test_chat.py`，不要破坏真实会话来模拟故障。
7. 若要验证真实模型，在独立临时工作区放一个只含“杏子 17，梨子 23”的 `fruit.txt`。先让模型写一段中文，再让它读文件，下一轮要求把总数写入 `total.txt`。核对磁盘上的 40、`/diff T1` 和 `/btw 水果合计多少`。观察 `/cost`，临时提问不在统计内。用 `/clear` 新建对话，再用 `/resume` 按标题找回，检查刷新后历史仍在。

## 修改边界

保持 API 与执行入口分离。新增接口时同时更新契约、前端解析和失败分支测试。新增上游组件时记录来源与修改范围，检查网络请求、存储键、许可证和对原服务端的依赖。用户数据、凭据、`.agentlab/`、`node_modules/`、构建产物和本地笔记均不进入提交。

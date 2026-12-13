# 本地开发与验证

[首页](../README.md) · [总体架构](architecture.md) · [接口](frontend.md) · [执行层评测](evals.md)

## 环境与启动

从仓库根目录执行。Python 最低版本为 3.11，使用 uv 管理。Web 使用 Node.js 和 `package.json` 中固定的 pnpm 版本。本轮验证环境为 Python 3.11、Node.js 26 和 pnpm 10.33.0。

```bash
uv sync --locked --extra dev --extra server
uv run --extra dev --extra server agentlab-server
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

开发服务器遇到端口占用会报错。不要把上游仓库的环境变量、密钥、桌面服务或用户数据复制到本项目。当前无远程访问认证，仅按本机模式运行。

## 检查服务

```bash
curl -fsS http://127.0.0.1:8811/api/health
curl -fsS http://127.0.0.1:8811/api/bots
curl -N http://127.0.0.1:8811/api/events
```

第三条会保持连接，用 Ctrl+C 结束。三处 `serverId` 应一致。如果直连正常而浏览器显示断开，再访问 `http://127.0.0.1:5188/api/health` 检查代理与端口。`/openapi.json` 提供 HTTP 路由定义，SSE 帧格式见[启动协议](frontend.md#启动协议)。

## 验证命令

```bash
uv lock --check
uv run --extra server --extra dev pytest tests/server tests/test_architecture.py tests/runtime -q
uv run --extra server --extra dev pytest -q
uv run agentlab --help
```

使用 `server` 和 `dev` 两个 extra 运行完整回归。单独运行 Harness 测试时，缺少 Web 依赖会跳过服务接口测试。测试使用临时用户目录与模拟模型，不要求提供真实 API key。按改动选择 `tests/test_agent.py`、`tests/test_tools.py`、`tests/test_permissions.py`、`tests/test_env.py` 或 `tests/tui/` 缩短反馈周期。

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

1. 正式页显示空工作区，网络面板出现事件流和快照请求，无示例人物或发送按钮。
2. 保持页面打开，停止服务。页面显示断开，重启后自动恢复，快照实例 ID 随之变化。
3. 进入示例页并检查房间、私聊、搜索、拖动侧栏、深浅色、手机抽屉、引用、提及、代码与只读审批。演示期间没有 `/api` 请求，刷新后临时输入消失。
4. 在 [生产预览](http://127.0.0.1:4188/) 核对真实空态，检查 `dist/` 没有 `preview.html` 和样例对话，许可文件随产物保留。

## 修改边界

保持 API 与执行入口分离。新增接口时同时更新契约、前端解析和失败分支测试。新增上游组件时记录来源与修改范围，检查网络请求、存储键、许可证和对原服务端的依赖。用户数据、凭据、`.agentlab/`、`node_modules/`、构建产物和本地笔记均不进入提交。

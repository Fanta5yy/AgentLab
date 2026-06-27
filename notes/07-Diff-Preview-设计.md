# Diff Preview 设计

`agentlab/core/diff_preview.py` 负责在写文件类工具真正执行前生成只读 unified diff。它服务于审批体验：用户在批准 `write_file` 或 `edit_file` 前可以看到预期变更。

## 支持的工具

当前只支持：

- `write_file`
- `edit_file`

其他工具返回 `None`，TUI 不显示 diff。

## 只读原则

diff preview 必须不产生副作用。它只读取当前文件内容、根据工具参数计算新内容，然后用 `difflib.unified_diff()` 生成文本 diff。

真正写入仍然发生在审批通过后的工具执行阶段：

```text
build_diff_preview()
  -> permission_requested
  -> 用户批准
  -> registry.run_validated()
  -> WriteFileTool/EditFileTool.run()
```

这个顺序保证了“展示 diff”和“修改文件”之间有清晰的权限边界。

## 错误也要可展示

preview 失败时不会抛异常中断主链路，而是返回带 `error` 的 `DiffPreview`。常见错误：

- 缺少 path。
- 路径逃逸 workspace。
- 目标路径不是文件。
- `edit_file.old` 为空。
- old text 找不到。
- old text 命中多处但没有 `replace_all`。

TUI 可以把这些错误显示为“diff preview unavailable”，同时工具本身后续仍会经过参数校验和权限判断。

## 为什么不复用工具执行结果

预览不能调用真实工具，因为真实工具会写文件。单独实现 preview 逻辑有少量重复，但换来更强的安全性和更好的审批体验。

当前重复主要集中在 `edit_file` 的 old/new 替换规则。未来如果替换逻辑变复杂，可以抽出纯函数供 preview 和工具共同使用。

## 测试重点

`tests/test_diff_preview.py` 覆盖：

- 新文件写入 diff。
- 覆盖已有文件 diff。
- 单处替换 diff。
- `replace_all` diff。
- old text 缺失时返回错误。
- preview 不会实际写入文件。

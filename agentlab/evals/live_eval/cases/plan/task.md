先检查源码并在当前 Plan 文件写出具体修改计划，调用 ExitPlanMode 提交审批；批准后再改动源码。
将 app.email 和 app.console 中重复的 display_name 提取到 app.names，两个模块必须导入同一个共享函数。
统一行为：first/last 各自去除两端空白并 title()；忽略空字段，字段之间只用一个空格；均为空返回空字符串。
保留 email.greeting 和 console.label 的现有输出前缀与函数签名。

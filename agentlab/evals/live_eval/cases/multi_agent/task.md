完成 weather 包的温度转换和摘要。
请先调用 Agent 工具，以 explore 子 Agent、readonly 隔离、run_in_background=false 委派一次源码与边界检查；
子 Agent 应阅读源码和公开测试，返回建议，由你等待其结果并据此实现。子 Agent 不负责改代码。
units.c_to_f(c) 返回摄氏到华氏的数值；summary.summarize 接收摄氏温度可迭代对象，返回
{"count": 数量, "min_f": 最低华氏温度, "max_f": 最高华氏温度, "mean_f": 平均华氏温度}。
空输入时 count=0，其余值为 None；必须支持只能遍历一次的生成器；不修改调用方列表。
不要切换子模型。实现完成后运行测试。

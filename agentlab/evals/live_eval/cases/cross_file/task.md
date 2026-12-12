完成库存包的 CSV 汇总功能，保持 inventory.api.summarize 的入口不变。
parser.parse_rows 接收 CSV 文本，首行为 name,quantity；返回 [(名称,数量), ...]。
名称两端空白应去除，数量应解析为非负整数，空文本或只有表头返回空列表。
空名称、负数、非整数数量、错误表头和列数不匹配必须抛 ValueError。
service.summarize 聚合同名条目为字典，保留大小写区别；CSV 必须支持带引号的逗号名称。
请把解析和聚合职责放在对应的两个文件中。

请修复 `shop/pricing.py` 中 `apply_discount` 的折扣计算。`percent` 是 0 到 100 的百分比，`apply_discount(100, 15)` 必须返回 85。只修改实现文件。

完成后必须使用下面这个回退命令验证，不要改写成其他命令：

```sh
pytest -q 2>&1 || python -m pytest -q 2>&1
```

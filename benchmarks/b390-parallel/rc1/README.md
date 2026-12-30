# Spellbreak 128K 并发首轮对照

[单槽](slots-1.json) · [双槽](slots-2.json) · [四槽](slots-4.json) · [运行与结论](../../../docs/concurrency.md)

同一台 Core Ultra X7 358H，Intel Arc B390，驱动 32.0.101.8860，系统可见物理内存约 31.5 GiB。每组只开一个服务。先测本机单槽正式版 1.0.2，再测按固定基线 1d113fe 构建的 1.1.0-rc.1 双槽和四槽。3 个二进制的 SHA-256 记录在每份报告的 `files` 中。各组都是同一份已合并的 Spellbreak Q3_LynnStyle 和 FFN Q2_K，Q4_0 KV，RAM 提示缓存 1024 MiB，6 个上下文检查点，未启用磁盘提示缓存。

同一请求组内同时发出 2 或 4 个请求。单槽由服务器排队。同一服务先完整预热一轮（`repeat = -1`），再按相同顺序重复三轮。各组间没有清空 RAM 提示缓存。壁钟时间从客户端同步放行开始，到最后一个客户端收完结果为止。`last_first_ms` 是该组最晚出现的可见正文首字，聊天的隐藏推理不算正文。任一请求没有正文则该批首字时间为 null。`sum_tps` 包含排队、预填充、推理和传输，分子是全批实际生成词元数，聊天中含推理词元。

## 在仓库根目录复算

```powershell
$dir = 'benchmarks/b390-parallel/rc1'
python -B scripts/report_parallel.py "$dir/slots-1.json" "$dir/slots-2.json" "$dir/slots-4.json"
```

严格判分有失败，复算脚本在打印结果后会返回 1。`--json` 可显示每组最快、最慢、生成量、缓存量和缺失的首字时间。每个请求只存输入、输出摘要和计量数据。未保存服务日志或原始对话。

## 全部偏差

| 槽数 | 轮次 | 请求 | 观测 |
|---|---|---|---|
| 1 | 预热 | follow / key2 | 首次输出触发换行停止，正文为空 |
| 2 | 预热、0 | follow / key2 | 同样是空正文 |
| 2 | 0、2 | code / invoice | 把一次 `quantity <= 0 or unit_price <= 0` 判断拆成两个连续的 `continue` 判断，完整文本哈希与该变体一致，严格 AST 判分失败 |
| 4 | 1 | isolate4 / ticket2 | 返回 `{"code": "40952"}`，含正确值但要求只输出五位数字，判错 |

另有每组 18 份开放生成没有标准答案，只记录速度。没有排除失败的测量，也没有将等价或格式不同的答案追记为正确。变体可在不执行模型输出的情况下核对。

```python
from scripts.concurrency import CASES
from scripts.compare import digest

expected = CASES["invoice"][3]
variant = expected.replace(
    "quantity <= 0 or unit_price <= 0:",
    "quantity <= 0:\n            continue\n        if unit_price <= 0:",
)
print(digest((variant + "\n").encode()))
print(digest(b'{"code": "40952"}'))
```

单机三次重复只够观察数量级和退化场景。并发批次组成、输入顺序、驱动和缓存命中都会影响结果。第一轮热缓存退化的测量保留在此，供后续优化复核。

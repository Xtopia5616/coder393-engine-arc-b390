# 在 rc.5 单独更换 RAM 缓存实现

为了分辨提速来自哪里，保留 rc.5 的计算库和调度配置，只换 `llama-server-impl.dll`。相同九个二进制文件运行三种模式。`pb` 自动压缩，`pbo` 关闭压缩，`pba` 压缩后立即解码并与原始主模型、草稿模型两份字节逐一比较。本页是开发时的隔离试验。[完整构建的对照](README.md)另列。

## 测量方法

单进程、总窗口 128K，使用 Spellbreak 合并版和 FFN Q2_K 草稿。每组在各槽各放一份独有历史，长度从 4096 词元起，每槽增加 11。顺序装入所有组，再按原顺序回访。每次只生成一个词元，回复不进入下一次输入。四槽三组表示轮流访问 12 份历史，只有四条在同时执行。计时从发送请求到该组收齐。首次读取是所有组的合计，回访一轮是各组耗时合计的中位数。命中指至少复用一个输入词元。记录既包括 HTTP 传输也包括缓存保存和恢复，不含加载模型。

## 固定槽位的独立请求

先列关再列开，每组使用独立 HTTP 请求，每项回访三轮。两侧输入摘要逐条配对。最后一列分别要求首选词元相同、前六候选及其分数逐项相同。每轮各请求的到达顺序与实际计算宽度会变化。

| 负载 | 首次读取（秒） | 回访一轮（秒） | 命中 / 请求 | 重算词元 | 回访首词元 / 前六及分数一致 |
|---|---:|---:|---:|---:|---:|
| 2 槽 × 3 组，512 MiB | 35.664 → 36.023 | [29.446](pbo-rotate2-small.json) → [1.855](pb-rotate2-small.json) | 3/18 → 18/18 | 61529 → 54 | 18/18，0/18 |
| 2 槽 × 5 组，1024 MiB | 58.823 → 58.462 | [41.463](pbo-rotate2-normal.json) → [2.739](pb-rotate2-normal.json) | 10/30 → 30/30 | 82061 → 93 | 30/30，0/30 |

默认额度 1024 MiB 下，关闭时出现 20 次整条淘汰，开启后为零。两者记录的缓存峰值分别为 915.545 和 972.605 MiB。保留更多历史会用满原来闲置的预算。这种加速只适用于原本会被淘汰、又需要回访的历史。

- [双槽改倒数第 8 个词元](pb-rotate2-tail.json)时，512 MiB 下全部 18 次回访都命中，每次重算 512 个词元，整轮中位 6.573 秒。[逐字节复核](pba-rotate2-tail.json)覆盖了 38 个压缩检查点，实际回访恢复 36 个，中位 6.714 秒。
- 四槽 1024 MiB 下，[原样回访](pb-rotate4-normal.json)中位 2.664 秒，共重算 99 个词元。[改倒数第 64 个词元](pb-rotate4-change.json)中位 14.607 秒，共重算 18432 个词元。两者均命中 36/36。上一个[直接移除检查点的方案](../cache-probes/README.md)在这种编辑中损失了大多数命中。
- 四槽 512 MiB 下再交替发送四份工作日志、两条长对话及其追问。先预热一轮，再测三轮。每轮中位从[关闭的 42.294 秒](pbo-desk4-512.json)降至[开启的 26.247 秒](pb-desk4-512.json)。三轮重算 32464 → 309 个词元。逐字通过从 22/24 降为 21/24，两次预热也都没通过发票题。差异集中在非正数判断的写法，保留原判。工作日志组输出长度不同，不能直接当成生成速度的变化。


## 固定提交顺序

每批用一次 `/completion` 数组请求，便于检查物理槽号和每条输入的复用长度。两侧均测两轮回访。

| 负载 | 首次读取（秒） | 回访一轮（秒） | 命中 / 请求 | 重算词元 | 回访首词元 / 前六及分数一致 |
|---|---:|---:|---:|---:|---:|
| 2 槽 × 3 组，512 MiB | 35.221 → 35.269 | [34.868](pbo-j2x3-4096-512-0-2.json) → [1.672](pb-j2x3-4096-512-0-2.json) | 0/12 → 12/12 | 49218 → 42 | 12/12，0/12 |
| 4 槽 × 3 组，1024 MiB | 72.171 → 70.880 | [71.037](pbo-j4x3-4096-1024-0-2.json) → [2.236](pb-j4x3-4096-1024-0-2.json) | 0/24 → 24/24 | 98700 → 78 | 15/24，0/24 |

开关压缩改变了哪些状态可以恢复，进而改变需要重算的长度、同批的词元数和缓存布局。双槽回访时首选词元 12 次全同，前六及分数却没有一条全同。四槽回访时有 9/24 的首选词元也改变了。逐字节复核只证明压缩和解压恢复的检查点一致，不能用来保证整段生成完全相同。

接着保持压缩开启，每次只将一路历史中从四分之一到二分之一的内容倒序。测量脚本会拒绝槽号、输入长度、缓存长度或重算数量不匹配的对照。只统计未改动的请求，跳过初次预填充。

| 固定负载 | 改第一路，其他请求前六及分数相同 | 改最后一路，其他请求前六及分数相同 |
|---|---:|---:|
| 双槽、六份历史 | [6/6](pb-j2x3-4096-512-0-2-p0.json) | [6/6](pb-j2x3-4096-512-0-2-p1.json) |
| 四槽、十二份历史 | [18/18](pb-j4x3-4096-1024-0-2-p0.json) | [18/18](pb-j4x3-4096-1024-0-2-p3.json) |

## 复测方法

`bae9bec` 包含准备合入的编码逻辑。用 [试验差异](preview.patch)（`git apply benchmarks/b390-parallel/rc6/preview.patch`） 可在其独立工作树中还原这份试验用源码。试验与正式代码的差异涉及启用条件和异常处理。试验中的有效输入同时满足两组条件，正式版会在校验失败时停用压缩并报告错误。按[构建说明](../../../engine/README.md)完整编译。复刻单库对照时，仅替换测试副本里的服务器实现 DLL。请勿改动日常运行库。

下列命令把关、开和只改第一路的试验分开放在新目录。每组使用一个有序数组，轮流提交三组不同的历史。去掉 `--joint` 可测试独立请求。用 `--edit-tail 8 --cache-pack audit` 可复核修改倒数第八个词元的情况。

```powershell
$server = "build/example/llama-server.exe"
python -B scripts/cache_rotation.py --server $server --slots 2 --length 4096 --groups 3 --rounds 2 --cache-ram 512 --joint --cache-pack off --out bench-runs/j-off --gpu-memory
python -B scripts/cache_rotation.py --server $server --slots 2 --length 4096 --groups 3 --rounds 2 --cache-ram 512 --joint --out bench-runs/j-on --gpu-memory
python -B scripts/cache_rotation.py --server $server --slots 2 --length 4096 --groups 3 --rounds 2 --cache-ram 512 --joint --change-slot 0 --out bench-runs/j-peer --gpu-memory
python -B scripts/cache_rotation.py --compare bench-runs/j-off/run.json bench-runs/j-on/run.json
python -B scripts/cache_rotation.py --compare-peers bench-runs/j-on/run.json bench-runs/j-peer/run.json
python -B -m unittest discover -s tests -p test_checkpoint_preview.py
```

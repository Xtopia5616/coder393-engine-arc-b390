# coder393-engine-arc-b390

这是 **Muse Glimmer 1.5 30B Coder393 的配套 Windows 推理引擎**，专为 **Intel Arc B390** 调优了 Vulkan 计算内核和 DFlash2 投机解码。

| 使用场景 | 版本 | Windows x64 免编译包 |
|---|---|---|
| 单人长对话、需要完整 128K 窗口 | [v1.0.2 正式版](https://github.com/Xtopia5616/coder393-engine-arc-b390/releases/tag/v1.0.2) · 单槽 | [下载 ZIP](https://github.com/Xtopia5616/coder393-engine-arc-b390/releases/download/v1.0.2/coder393-on-intel-arc-b390-v1.0.2-windows-x64.zip) · [SHA-256](https://github.com/Xtopia5616/coder393-engine-arc-b390/releases/download/v1.0.2/coder393-on-intel-arc-b390-v1.0.2-windows-x64.zip.sha256) |
| 两个项目同时开发、批量编辑 | [v1.1.0-rc.6 预发布](https://github.com/Xtopia5616/coder393-engine-arc-b390/releases/tag/v1.1.0-rc.6) · 1、2、4 槽 | [下载 ZIP](https://github.com/Xtopia5616/coder393-engine-arc-b390/releases/download/v1.1.0-rc.6/coder393-engine-arc-b390-v1.1.0-rc.6-windows-x64.zip) · [SHA-256](https://github.com/Xtopia5616/coder393-engine-arc-b390/releases/download/v1.1.0-rc.6/coder393-engine-arc-b390-v1.1.0-rc.6-windows-x64.zip.sha256) |

两版都默认单槽，包含引擎和 Python，模型单独下载。当前源码为 **v1.1.0-rc.6**。需要网页工作台、断点续跑和独立复审时，可配合 [Coder393 Suite v0.1.3](https://github.com/Xtopia5616/coder393-suite-arc-b390/releases/tag/v0.1.3) 使用。

[快速开始](#快速开始) · [单进程多槽](#单进程多槽) · [历代优化](#历代优化) · [实测与复现](docs/benchmark.md) · [贡献与成效](docs/credits.md) · [文档索引](docs/README.md) · [English](docs/english.md)

**主模型二选一**　[Xtopia 的 Spellbreak Q3 合并版](https://huggingface.co/Xtopia/Muse-Glimmer-1.5-30B-Coder393-EfficientThink-Spellbreak-GGUF/blob/3b50624f52d505d380af200c23b3b8419ad6ce19/Muse-Glimmer-1.5-30B-Coder393-EfficientThink-Spellbreak-Q3_LynnStyle.gguf) 或 [nerkyor 的原版 Q3](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink/blob/3e1508a670e83a619ee9b7d932455bfc4b752ede/GGUF/Muse-Glimmer-1.5-30B-Coder393-EfficientThink-Q3_LynnStyle.gguf)。两者共用 [DFlash2 FFN Q2_K 草稿](https://huggingface.co/Xtopia/Muse-Glimmer-1.5-30B-Coder393-EfficientThink-Spellbreak-GGUF/blob/3b50624f52d505d380af200c23b3b8419ad6ce19/dflash-Muse-Glimmer-1.5-30B-Coder393-Assistant-FFN_Q2_K.gguf)。Spellbreak 已合并强度 0.5 的 LoRA，可直接启动。

## 同一台 B390 上，实际快多少

### 并发版的收益与限制

以下对照使用同一台 B390、Spellbreak 合并版和 FFN Q2_K 草稿。时间越短越好。**216 条固定编辑请求的可见结果逐条一致，总耗时缩短 15.3%。** 包含排队、重构和长文问答的混合任务中，双槽通过数有所下降。

| 对照项目 | rc.4 | rc.6 |
|---|---:|---:|
| [并发补全与聊天编辑](benchmarks/b390-parallel/rc6/clients.md) · 216 条合计 | 148.012 秒 | **125.362 秒** |
| [双槽混合任务](benchmarks/b390-parallel/rc6/tasks.md) · 严格通过数 | 126/144 | 121/144 |
| [四槽混合任务](benchmarks/b390-parallel/rc6/tasks.md) · 严格通过数 | 127/144 | 126/144 |
| [双槽完成四个项目](benchmarks/b390-parallel/rc6/sessions.md) · 两轮合计 | 693.49 秒 | **663.67 秒** |
| [四槽完成四个项目](benchmarks/b390-parallel/rc6/sessions.md) · 两轮合计 | 700.68 秒 | **636.86 秒** |

项目对照使用当时的工作台提交 `9acfd1e`。双槽的模型调用从 32 次变为 28 次，四槽从 38 次变为 32 次。这两行是完成整批任务的时间，包含解题步骤变化。要看相同工作量下的速度，优先看第一行。

### 单槽与官方版本对照

下面保留 v1.0.1 使用 nerkyor 原版主模型、32K 窗口的历史结果。

**长文预填充**　首次读入 9,507 个词元用时 **12.82 秒**，官方最快一组为 27.51 秒，输入吞吐约为其 **2.15 倍**。

**代码重构**　Python 和 C++ 各一道重构题，四组返回的代码逐字一致。官方版开启 DFlash2、草稿上限设为 15 后，合计等待从 **59.36 秒降到 17.11 秒**。本项目用时 **10.43 秒**，再省 **39%**。

| 任务 | 官方无草稿 | 官方 DFlash2 上限 3 | 官方 DFlash2 上限 15 | 本项目 |
|---|---:|---:|---:|---:|
| 长文预填充（Prefill），无缓存 | 342.51 输入 tps | 345.58 输入 tps | 340.74 输入 tps | **741.81 输入 tps** |
| 代码局部重构，2 题均通过 | 7.19 tps | 15.83 tps | 28.67 tps | **46.32 tps** |
| 中文局部编辑，2 题 | 7.23 tps | 15.99 tps | 29.90 tps | **52.98 tps** |
| 中文续写，3 段各 64 词元 | 7.27 tps | 5.54 tps | 2.97 tps | **8.57 tps** |
| 中文短答，2 题合计等待 | 3.93 秒 | 2.95 秒 | 3.85 秒 | **1.84 秒** |
| 长文查码，聊天接口 4 题总等待 | 56.79 秒 | 46.55 秒 | 65.57 秒 | **25.23 秒** |

同机、同一原版主模型，32K 窗口，单轮实测。预填充按输入计速，其余 tps 按生成计速。固定[温度 0](docs/usage.md#温度与采样)以减少采样波动。中文编辑通过率为官方版 1/2、本项目 2/2，输出长度不同。续写仅测速。[测试条件、接受率与完整结果](docs/benchmark.md)

## 这些收益来自哪里

| 贡献者 | 工作与成效 |
|---|---|
| Meta Superintelligence Labs、nerkyor | Muse Glimmer 提供模型架构。nerkyor 完成 Coder393 后训练与 GGUF 量化。作者的 BF16 评测中，思考词元总量减少 37.5%，综合答对数 732 → 731 / 798 |
| DFlash 研究团队、Inco AI、llama.cpp 与 ggml 社区 | 并行草稿、主模型验证、Vulkan 量化计算、缓存和服务接口。仅用[官方程序](https://github.com/ggml-org/llama.cpp/releases/tag/b13681)，重构速度就从 7.19 提升到 28.67 tps |
| Xtopia（本项目） | 将草稿模型的 20 个前馈层权重重新量化为 Q2_K，文件缩小 **33.35%**，三组投机解码均使用这份草稿。针对 B390 优化矩阵和注意力内核，自适应调整草稿长度，复用原文片段并校准中文候选。重构速度较官方同上限高 **62%** |

[贡献者、原始论文与上游合并记录](docs/credits.md) · [逐题数据](benchmarks/b390-32k/v1.0.1/README.md)

## 快速开始

### 方式一　下载 Release（推荐）

1. 从[正式版](https://github.com/Xtopia5616/coder393-engine-arc-b390/releases/tag/v1.0.2)或[多槽预发布版](https://github.com/Xtopia5616/coder393-engine-arc-b390/releases/tag/v1.1.0-rc.6)选择文件名以 `windows-x64.zip` 结尾的附件，下载配套的 `.sha256`，核对后解压到新的可写 NTFS 目录。GitHub 的 `Source code` 包仅供自行编译。[驱动与校验方法](docs/windows.md)
2. 阅读[模型条款](docs/models.md)，按下表选一行，先双击下载脚本，再双击启动脚本。首次下载约 14.9 GB。已有模型可[直接指定路径](docs/models.md#使用已有文件)。
3. 服务就绪后，在解压目录另开 PowerShell 运行 `.\smoke-test.cmd`，预期答案为 `96`。切换模型前按 Ctrl+C 停止当前服务。

| 选择主模型 | 下载并校验 | 启动 |
|---|---|---|
| [nerkyor 原版（默认）](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink) | `download-models.cmd` | `start.cmd` |
| [Xtopia Spellbreak 合并版](https://huggingface.co/Xtopia/Muse-Glimmer-1.5-30B-Coder393-EfficientThink-Spellbreak-GGUF) | `download-spellbreak.cmd` | `start-spellbreak.cmd` |

两个入口共用草稿，主模型分开保存。想在自己的机器上测速，可在服务就绪后双击 `prefill-test.cmd`，默认跑三次并显示中位数。[预填充对比](docs/benchmark.md#prefill) · [功能复测](docs/validation.md#v102)

### 单进程多槽

rc.6 只加载一份主模型和一份草稿。按需求选一行，在解压目录的 PowerShell 里运行。使用 nerkyor 原版时把 `start-spellbreak.cmd` 换成 `start.cmd`。

| 同时处理 | Spellbreak 启动命令 | 总窗口 128K 时每槽 |
|---|---|---:|
| 一条长会话 | `.\start-spellbreak.cmd` | 128K |
| 两个独立项目 | `.\start-spellbreak.cmd --slots 2` | 64K |
| 四条较短任务 | `.\start-spellbreak.cmd --slots 4` | 32K |

**双槽只用一路会慢多少？** 同版六轮中位数对照中，1K 提示少用 4.22% 时间，4K 至 60K 的五档多用 1.42% 至 3.71%，36 条续写逐条相同。空槽的窗口不会借给另一槽。单个任务需要超过 64K 时选单槽。[测试条件与逐档耗时](benchmarks/b390-parallel/rc6/README.md)

**能否用两个双槽进程代替四槽？** 两个客户端可以同时连接同一服务。启动器只允许一个推理服务，换端口也一样。在这台 32 GB 共享内存的 B390 上，单进程可以共享模型、合并请求，并在条件满足时复用相同前缀。需要四路并发时用 `--slots 4`。[内存估算与进程边界](docs/concurrency.md#多个客户端和多个推理进程)

内存紧张时，可用 `.\start-spellbreak.cmd --slots 2 --context 65536 --cache-ram 256`，每槽 32K。旧提示可能需要重算。切换配置前按 Ctrl+C，等旧服务退出。[并发用法](docs/concurrency.md) · [空闲槽与内存实测](benchmarks/b390-parallel/residency/README.md)

### 配合 Suite 工作台

把 [Engine rc.6](https://github.com/Xtopia5616/coder393-engine-arc-b390/releases/download/v1.1.0-rc.6/coder393-engine-arc-b390-v1.1.0-rc.6-windows-x64.zip) 和 [Suite v0.1.3](https://github.com/Xtopia5616/coder393-suite-arc-b390/releases/download/v0.1.3/coder393-suite-arc-b390-v0.1.3-windows-x64.zip) 分别解压到同一个父目录，让 `coder393-engine-arc-b390` 与 `coder393-suite-arc-b390` 成为同级文件夹。在引擎目录运行 `download-spellbreak.cmd` 准备工作台默认模型，然后进入工作台目录。

```powershell
.\suite.cmd doctor --offline --slots 2
.\start.cmd --slots 2
```

第一条命令只检查本地安装。第二条打开 [127.0.0.1:8393](http://127.0.0.1:8393)，首次提交任务时按需启动引擎，也可复用已在运行的匹配服务。只对可信项目启用自动验收。[Suite 使用指南](https://github.com/Xtopia5616/coder393-suite-arc-b390#第一次使用)

### 方式二　从源码构建

需要修改引擎时，按[源码构建指南](engine/README.md#从源码构建)编译，再[准备配套模型](docs/models.md)。使用 Spellbreak 运行 `.\start-spellbreak.cmd`，使用原版运行 `.\start.cmd`。

### 接入客户端

OpenAI 兼容基址为 `http://127.0.0.1:8093/v1`，按 Ctrl+C 停止。**配套主模型默认温度为 1.0**。复现测速、局部编辑或重构时，建议在请求中设 `temperature = 0`。满足其他条件时，引擎可复用原文或校准中文候选。[温度与采样](docs/usage.md#温度与采样)

**v1.0.2** 沿用内部 v0.5.5 策略，默认单槽、128K、Q4_0 KV、内存提示缓存。可用物理内存低于 256 MiB 时停止推理。[参数和故障排查](docs/usage.md) · [测试与版本选择](docs/validation.md) · [更新记录](CHANGELOG.md)

## 历代优化

**早期两道代码题的结果刚好相反。** 同样允许一次提出 15 个候选，写四则函数时，生成速度达到关闭草稿时的 2.77 倍，合并区间时却只剩六成多。于是我们开始按验证成本选草稿长度，后来又把优化重点放到 GPU 读写和编辑时的原文复用上。

预填充指读入提示，tps 表示每秒处理的词元数。**每行只比较当轮配置，增幅不可累加。** [完整实验记录与现行策略](docs/history.md)

### 从固定草稿到纯 GPU 推理

| 阶段 | 改动 | 当轮实测 |
|---|---|---|
| 固定上限 15 | Vulkan 主模型配 CPU 草稿，同一开关测两道代码题 | 四则函数 7.16 → 19.84 tps，区间合并 6.57 → 4.15 tps |
| G128 原型 | NPU 运行草稿投影，按接受率在 15、8、4 之间切换 | 区间合并自动档 6.57 tps，固定 4 为 8.48 tps |
| v0.2 调度 | CPU 草稿从 15 起步，低命中时延长暂停时间 | 四则函数三次平均，固定上限 15 为 18.96 tps，自动退避为 23.53 tps |
| v0.2 缓存 | 主模型 KV 从 Q8_0 改为 Q4_0 | 65,060 词元检索，KV 占用 488.62 → 258.68 MiB |
| v0.2 滑窗 | 主模型读取全文，只为草稿保留末段状态 | 129,356 词元冷预填充 593.24 → 537.56 秒 |
| v0.3 | 从看命中率改为估算验证成本，短追问分小批处理 | 同一构建对比 v0.2 策略，恢复缓存后四次检索 64.35 → 29.06 秒 |
| v0.3.1 | 短输入偶尔失速时允许再试一轮，减少过早降档 | JSON 排序 11 → 7 轮，6.51 → 6.19 秒，四项热态代码稍慢 |
| v0.3.2 | 无缓存请求合并预填充批次 | 8K 预填充 26.18 → 24.36 秒，连同生成共省 1.30 秒 |
| v0.3.2 Vulkan | 调整前馈层权重解包与读取 | 8K 预填充 24.86 → 24.35 秒，差距小于单轮波动 |
| v0.3.2 Pair | 相邻两行权重交错排列，让预填充与解码共用 | 开启草稿后，8K 预填充加生成 31.31 → 31.38 秒 |
| v0.3.3 | 把草稿移到 GPU，拆分输出矩阵并调整小批量验证 | C++ LRU 实现 11.78 → 24.99 tps |
| v0.3.4 | 草稿前馈层改用 Q2_K，结合常用词表和动态词表 | 同一 LRU 任务 24.99 → 26.58–26.65 tps |
| v0.3.5 | 专用 Q3_K 内核，跳过无用草稿计算 | 8K 预填充 23.51 → 20.58 秒，LRU 生成 26.50 → 20.97 tps |
| v0.3.5.1 | 优化尾批、缓存动态词表，试验融合计算 | 发现缓存键错误，代码输出由 256 缩到 98 个词元，排除这轮成绩 |
| v0.3.6 | 让 NPU 并行处理 18 层前馈网络中的部分投影 | 8K 首次预填充多花 1.89 秒，第二次少等 0.49 秒 |
| v0.3.7 | 一次 GPU 提交上限由 100 增至 500 个节点 | 纯 GPU 第二次 8K 预填充 20.824 → 20.436 秒 |
| v0.3.8 | 比较异构与纯 GPU，修正 Q3_K 共享内存竞争 | 32K 预填充 89.75 → 85.67 秒，纯 GPU 还多留约 3 GiB 可用内存 |
| v0.3.9 至 v0.3.9.6 | 逐轮筛选注意力、矩阵读取、整数投影与微批大小 | v0.3.9.6 读入 8K，微批设为 256 / 512 / 1,024 时分别耗时 18.094 / 17.682 / 20.261 秒 |
| v0.3.9.7 | 缩小归约分块，每组共享内存由 32 KB 减至 16 KB | 对照 v0.3.8，三次独立进程的 8K 预填充中位数 19.850 → 16.442 秒 |
| v0.3.9.8 | 合并相邻行的读取与解包，少读重复的缩放信息 | 沿用三次独立进程口径，8K 预填充 16.442 → 15.716 秒 |

### Vulkan 内核和长文推理

| 阶段 | 改动 | 当轮实测 |
|---|---|---|
| v0.4.0 | 一个矩阵块覆盖 512 个词元，减少重复解量化 | 首批 8K 筛选，v0.3.9 对照 534.29 → 新矩阵与门控组合 557.09 tps |
| v0.4.1 | 分开测试解码内核与可选的 FastFA | 127,160 词元预填充 396.24 → 370.33 秒，22 个短前缀中 1 个首选改变 |
| v0.4.2 | 合并 Hadamard 变换、乘法和量化，另测长文草稿上限 | 8K 检索上限 6 → 4，生成 14.92 → 15.88 tps，输出长度有变 |
| v0.4.3 至 v0.4.3c | 让前一算子按目标布局写入，再重用输入并预取下一块 | 32K 预填充，v0.4.2 常规版 69.51 → v0.4.3c 常规版 58.21 秒 |
| v0.4.3d | 按缓存长度选择 FastFA16 | 对比 v0.4.2 FastFA，128K 预填充 388.08 → 322.60 秒，生成 14.96 → 9.45 tps |
| v0.4.4 至 v0.4.4d | 从尝试跳过部分计算到按块读缓存、单遍加权 | v0.4.3 → v0.4.4d，128K 后续 C++ 请求 15.91 → 18.08 tps |
| v0.4.5a 至 v0.4.5c | 另做三套主模型前馈层量化，重新校准并核对得分 | 128K 预填充 v0.4.4d 438.4、v0.4.5a 381.3、v0.4.5b 371.3 tps，v0.4.5 三套额外权重均停用 |
| v0.4.6 至 v0.4.6i | 融合门控与量化计算，修复 Q2_K 两个半块混用偏移 | v0.4.6i 修复前后，同一重构题从失败转为通过，14.07 → 17.31 tps |
| v0.4.6j | 排除无效 KV 列，防止上一条请求干扰缩放 | 连续三次输出长度由 643 / 431 / 648 变为 643 / 643 / 643，正文一致 |
| v0.4.7 初版 | 加快预填充后，单独检查后续生成 | 128K 预填充约 293 → 260.48 秒，追问约 22.26 → 14.19 tps |
| v0.4.7r | 注意力按 32 列分块，七项解码融合保留两项 | 与 v0.4.6j 重新对照，128K 预填充 291.20 → 251.11 秒，追问 17.06 → 17.61 tps |
| v0.4.8 | 错开工作组读取矩阵的顺序，重写注意力的值向量读取 | 对比 v0.4.7r，32K 预填充 46.96 → 45.12 秒，另一道重构生成 19.27 → 16.64 tps |
| v0.4.9 | 让 Q4_0 缓存中的键直接参与整数点积 | 128K 追问从前后对照的 19.33、19.20 提至 22.00 tps，预填充未提速 |

### 长前缀、代码与中文编辑

| 阶段 | 改动 | 当轮实测 |
|---|---|---|
| v0.5.0 | 将长前缀与掩码尾块分开处理，合并归一化和打包 | 128K 预填充从 v0.4.9 两次均值 244.44 降到 235.28 秒，追问从约 20 降至 17.24 tps |
| v0.5.1 | 让使用相同 KV 头的工作组相邻，减少共享内存占用 | 读入 127,178 个词元 235.53 → 222.43 秒，追问生成 10.76 → 9.88 秒 |
| v0.5.2 中文与追问 | 扩充草稿汉字词表，合批处理最多 24 个新增词元 | 对比 v0.5.1，十次短追问 29.43 → 25.95 秒，最终答案均正确 |
| v0.5.2 代码 | 原文匹配充分时，一轮最多送验 15 个词元 | 修正计数后，常规 → 代码入口，三题重构 42.53 → 49.40 tps，86 → 70 轮 |
| v0.5.3 | 用实际命中与耗时决定何时暂停、重试复用 | 同版关闭 → 自动，三次重构 41.99 → 45.47 tps |
| v0.5.4 | 复用中文原文，用近期已确认的用词帮助预测 | 三次编辑补全 40.97 → 51.65 tps，验证 55 → 40 轮 |
| v0.5.5 | 用主模型评分校准后续候选，识别明确的替换指令 | 九次编辑 42.46 → 44.81 tps，接受率 76.25% → 78.02% |
| v0.5.6 实验 | 用主模型评分训练首位选择器，重排 16 个候选 | 128K 窗口下八段新续写 9.26 → 9.28 tps，平均每段省约 17 毫秒，未合入 |

### 从单槽正式版到多槽并发

v1.0.0 开始使用公开版本号。v1.1.0 的六轮候选实验中，rc.1 到 rc.5 是开发阶段的对照，当前多槽下载为 [rc.6](https://github.com/Xtopia5616/coder393-engine-arc-b390/releases/tag/v1.1.0-rc.6)。下表每行按该轮自己的条件比较。

| 阶段 | 主要改动 | 当轮观察 |
|---|---|---|
| [v1.0.0](CHANGELOG.md#v100) | 固定 llama.cpp b13681，把内部 v0.5.5 策略、启动器和模型校验合并到同一项目 | 保留单槽 128K、Q4_0 KV 和 256 MiB 物理内存停止线 |
| [v1.0.1](benchmarks/b390-32k/v1.0.1/README.md) | 避免单行补全在正文前后生成额外的聊天轮次 | 同一组可判分补全从 5/10 到 10/10，原有 29 项回归通过 |
| [v1.0.2](docs/validation.md#v102) | 增加 Spellbreak 合并版入口，修复单行编辑写完后重复要求的问题 | Spellbreak 从 9/10 到 10/10，原版仍为 10/10 |
| [v1.1.0-rc.1](benchmarks/b390-parallel/rc1/README.md) | 单进程支持多槽，各槽分开维护草稿状态，在相同前缀处分叉 | 128K 总窗口可分为 2 × 64K 或 4 × 32K，记录空正文与判分偏差 |
| [rc.2](benchmarks/b390-parallel/rc2/README.md) | 按当前请求确定共享边界，合并缓存副本中过近的检查点 | 同一构建三轮正式测试，单、双、四槽分别通过 72、71、72 项，满分各 72 |
| [rc.3](benchmarks/b390-parallel/rc3/README.md) | 隔离不同请求的量化缩放，修正完整前缀和滑窗复用 | 双、四槽各通过 70/72，均保留两次长提示追问空回复 |
| [rc.4](benchmarks/b390-parallel/rc4/README.md) | 保留系统提示检查点，合批处理短后缀，允许各槽独立复用原文 | 两条代码请求同时提交，单槽 10.843 秒，双槽 8.017 秒 |
| [rc.5](benchmarks/b390-parallel/rc5/README.md) | 按请求收集有效 KV 行，分开计算长提示和短回复的注意力 | 两路各 8K 的冷读和续写合计由 rc.4 的 30.530 秒降至 26.418 秒 |
| [rc.6](benchmarks/b390-parallel/rc6/README.md) | 内存紧张时无损压缩检查点，优化批量投影、验证和请求唤醒 | 对照 rc.4，216 条固定补全与编辑总耗时减少 15.3%，混合负载仍需逐项复验 |

[选型和验证](docs/validation.md#选型依据) · [当前生效的配置](launcher/profile.json) · [复跑公开基准](docs/benchmark.md)

## 授权

原创部分按 [MIT + No Capture 1.1](LICENSE) 公开源码。llama.cpp 和 ggml 保留[上游 MIT](licenses/llama.cpp.txt)。Release 另提供预编译运行库，模型权重单独下载。[来源和授权范围](NOTICE.md)

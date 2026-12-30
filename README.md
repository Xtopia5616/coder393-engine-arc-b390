# coder393-on-intel-arc-b390

这是 **Muse Glimmer 1.5 30B Coder393 的配套 Windows 推理引擎**，专为 **Intel Arc B390** 调优了 Vulkan 计算内核和 DFlash2 投机解码。

**[下载 Windows x64 免编译包](https://github.com/Xtopia5616/coder393-on-intel-arc-b390/releases/download/v1.0.1/coder393-on-intel-arc-b390-v1.0.1-windows-x64.zip)** · [快速开始](#快速开始) · [历代优化](#历代优化) · [实测与复现](docs/benchmark.md) · [贡献与成效](docs/credits.md) · [文档索引](docs/README.md) · [English](docs/english.md)

**配套模型（Hugging Face）**　[主模型 Q3_LynnStyle](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink/blob/3e1508a670e83a619ee9b7d932455bfc4b752ede/GGUF/Muse-Glimmer-1.5-30B-Coder393-EfficientThink-Q3_LynnStyle.gguf) ＋ [草稿模型 FFN Q2_K](https://huggingface.co/Xtopia/Muse-Glimmer-1.5-30B-Coder393-EfficientThink-Spellbreak-GGUF/blob/3b50624f52d505d380af200c23b3b8419ad6ce19/dflash-Muse-Glimmer-1.5-30B-Coder393-Assistant-FFN_Q2_K.gguf) · [下载与校验](docs/models.md)

## 同一台 B390 上，实际快多少

Python 和 C++ 各一道重构题，四组返回的代码逐字一致。官方版开启 DFlash2、草稿上限设为 15 后，合计等待从 **59.36 秒降到 17.11 秒**。本项目用时 **10.43 秒**，再省 **39%**。

| 任务 | 官方无草稿 | 官方 DFlash2 上限 3 | 官方 DFlash2 上限 15 | 本项目 v1.0.1 |
|---|---:|---:|---:|---:|
| 代码局部重构，2 题均通过 | 7.19 tps | 15.83 tps | 28.67 tps | **46.32 tps** |
| 中文局部编辑，2 题 | 7.23 tps | 15.99 tps | 29.90 tps | **52.98 tps** |
| 中文续写，3 段各 64 词元 | 7.27 tps | 5.54 tps | 2.97 tps | **8.57 tps** |
| 中文短答，2 题合计等待 | 3.93 秒 | 2.95 秒 | 3.85 秒 | **1.84 秒** |
| 长文查码，聊天接口 4 题总等待 | 56.79 秒 | 46.55 秒 | 65.57 秒 | **25.23 秒** |

同机单轮实测，32K 窗口，固定[温度 0](docs/usage.md#温度与采样)以减少采样波动。中文编辑通过率为官方版 1/2、本项目 2/2，输出长度不同。续写仅测速。[测试条件、接受率与完整结果](docs/benchmark.md)

## 这些收益来自哪里

| 贡献者 | 工作与成效 |
|---|---|
| Meta Superintelligence Labs、nerkyor | Muse Glimmer 提供模型架构。nerkyor 完成 Coder393 后训练与 GGUF 量化。作者的 BF16 评测中，思考词元总量减少 37.5%，综合答对数 732 → 731 / 798 |
| DFlash 研究团队、Inco AI、llama.cpp 与 ggml 社区 | 并行草稿、主模型验证、Vulkan 量化计算、缓存和服务接口。仅用[官方程序](https://github.com/ggml-org/llama.cpp/releases/tag/b13681)，重构速度就从 7.19 提升到 28.67 tps |
| Xtopia（本项目） | 将草稿模型的 20 个前馈层权重重新量化为 Q2_K，文件缩小 **33.35%**，三组投机解码均使用这份草稿。针对 B390 优化矩阵和注意力内核，自适应调整草稿长度，复用原文片段并校准中文候选。重构速度较官方同上限高 **62%** |

[贡献者、原始论文与上游合并记录](docs/credits.md) · [逐题数据](benchmarks/b390-32k/v1.0.1/README.md)

## 历代优化

本项目先让 B390 更快地读入长文，再让主模型用更少的验证轮数完成编辑。下面选取各阶段的同机对照。**每行有独立的测试条件，增幅不能累加。**

| 内部版本 | 做了什么 | 当轮实测 |
|---|---|---|
| [V2 → V3](docs/history.md#长对话与-gpu-草稿) | 根据近期表现自动调整草稿长度 | 四次长文检索合计 **64.35 → 29.06 秒** |
| V3.2 → V3.4 | 把草稿计算从 CPU 移到 GPU，同时调整量化、词表和矩阵内核 | C++ LRU 缓存实现 **11.78 → 约 26.6 tps** |
| [V4.6j → V4.7r](docs/history.md#vulkan-预填充与解码) | 融合 Vulkan 注意力和解码中的部分计算 | 128K 预填充 **291.20 → 251.11 秒** |
| [V5.0 → V5.1](docs/history.md#长文代码和中文) | 重排 KV 缓存的 GPU 工作组 | 读入 127,178 个词元 **235.53 → 222.43 秒** |
| V5.1 → V5.2 | 扩充汉字草稿词表，合批处理长对话里的短追问 | 十次追问总耗时 **29.43 → 25.95 秒**，最终答案均正确 |
| V5.3 关闭 → 自动 | 自动识别可复用的代码片段，收益低时暂停 | 三次重构 **41.99 → 45.47 tps** |
| V5.3 → V5.4 | 用中文原文中未改动的片段预测后文，交给主模型验证 | 三次局部编辑 **40.97 → 51.65 tps**，验证 55 → 40 轮 |
| V5.4 → V5.5 | 按主模型评分校准中文候选，识别明确的替换指令 | 九次编辑 **42.46 → 44.81 tps**，接受率 76.25% → 78.02% |

**公开版 v1.0.1 沿用 V5.5。** V5.6 试验了学习型首位选择器，128K 配置下八段新续写平均每段只省约 17 毫秒，未纳入默认策略。[完整优化记录与取舍](docs/history.md) · [V5.5 与 V5.6 选型依据](docs/validation.md#选型依据)

## 快速开始

### 方式一　下载 Release（推荐）

1. 下载 [v1.0.1 Windows x64 ZIP](https://github.com/Xtopia5616/coder393-on-intel-arc-b390/releases/download/v1.0.1/coder393-on-intel-arc-b390-v1.0.1-windows-x64.zip)（约 28 MB），完整解压到可写的 NTFS 目录。包内含引擎和 Python，无需编译。[SHA-256](https://github.com/Xtopia5616/coder393-on-intel-arc-b390/releases/download/v1.0.1/coder393-on-intel-arc-b390-v1.0.1-windows-x64.zip.sha256) · [驱动与运行库](docs/windows.md)
2. 阅读[模型条款](docs/models.md)，双击 `download-models.cmd` 下载并校验两份配套 GGUF（约 14.9 GB）。已有权重可[直接指定路径](docs/models.md#使用已有文件)。
3. 双击 `start.cmd`。服务就绪后，在解压目录另开终端运行 `.\smoke-test.cmd`，预期答案为 `96`。

### 方式二　从源码构建

需要修改引擎时，按[源码构建指南](engine/README.md#从源码构建)编译，再[准备配套模型](docs/models.md)并运行 `.\start.cmd`。

### 接入客户端

OpenAI 兼容基址为 `http://127.0.0.1:8093/v1`，按 Ctrl+C 停止。**配套主模型默认温度为 1.0**。复现测速、局部编辑或重构时，建议在请求中设 `temperature = 0`。满足其他条件时，引擎可复用原文或校准中文候选。[温度与采样](docs/usage.md#温度与采样)

**v1.0.1** 沿用 V5.5 策略，默认单槽、128K、Q4_0 KV、内存提示缓存。可用物理内存低于 256 MiB 时停止推理。[参数和故障排查](docs/usage.md) · [测试与版本选择](docs/validation.md) · [更新记录](CHANGELOG.md)

## 授权

原创部分按 [MIT + No Capture 1.1](LICENSE) 公开源码。llama.cpp 和 ggml 保留[上游 MIT](licenses/llama.cpp.txt)。Release 另提供预编译运行库，模型权重单独下载。[来源和授权范围](NOTICE.md)

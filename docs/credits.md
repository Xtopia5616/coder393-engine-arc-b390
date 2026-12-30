# 谁做了什么，收益如何衡量

[首页](../README.md) · [文档索引](README.md) · [历代实验](history.md) · [本机对照](benchmark.md)

这个项目能运行，首先依赖基础模型、后训练、量化、草稿算法、推理框架和 Vulkan 后端。这里按工作内容列出可追溯的贡献。模型考试分数、思考词元数、权重体积和实机生成速度衡量不同问题，无法折成一个贡献百分比。

## 1. 基础模型和后训练

| 贡献者与来源 | 完成的工作 | 如何看成效 |
|---|---|---|
| [Meta Superintelligence Labs](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) | 发布 Muse Glimmer 1.5 30B 基础模型及配套 DFlash-2 草稿体系。模型将局部滑窗层与全局注意力层结合 | 在当前 52 层架构中，39 层采用 2,048 词元的滑动窗口，13 层处理全局上下文。滑窗层的 KV 需求不必按全窗口长度增长。该架构为双方共有 |
| [nerkyor，Coder393 EfficientThink 模型卡第 1、4 节](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink/blob/3e1508a670e83a619ee9b7d932455bfc4b752ede/README.md) | 在 Muse Glimmer 基础上进行了两阶段在线 RLOO 后训练，发布 Coder393、GGUF 量化配方及配套草稿 | 作者的 BF16 对照中，LiveCodeBench 从 93/100 到 96/100，798 题的思考词元总数下降 37.5%。同组综合答对数从 732/798 到 731/798，部分项目有取舍 |
| [nerkyor，Q3_LynnStyle](models.md) | 本项目使用的混合量化主模型。按张量类型分配精度 | 文件约 12.87 GiB。作者公布的该量化版本为 736/798，LiveCodeBench 为 94/100。作者使用了不同推理设置，这些分数不能当成本机质量或加速度测试 |

更短的思考过程可以减少要生成的词元，运行时内核优化可以缩短每个词元的耗时。两者会同时影响用户等待时间。本机对照固定主模型，仅比较运行方式。

## 2. 并行草稿和权重体积

- [Jian Chen、Yesheng Liang、Zhijian Liu 等人的 DFlash](https://github.com/z-lab/dflash#citation) 利用主模型提供的特征，并行提出一组草稿，再交给主模型验证。这样一次验证有机会提交多个词元。
- [Inco AI 的 DFlash 2](https://inco.ai/blog/dflash2/) 改进了并行候选之间的选择和块内预测。团队在自己的评测中报告每次验证的有效产出增加，具体硬件与任务见原文。本机原版与项目版的草稿组都使用 DFlash2，不能把这项发明或其他硬件上的倍率归给本项目。
- Xtopia（本项目）对草稿模型的前馈层重新量化，发布了[与 B390 引擎配套的 FFN Q2_K 草稿模型](https://huggingface.co/Xtopia/Muse-Glimmer-1.5-30B-Coder393-EfficientThink-Spellbreak-GGUF/blob/3b50624f52d505d380af200c23b3b8419ad6ce19/dflash-Muse-Glimmer-1.5-30B-Coder393-Assistant-FFN_Q2_K.gguf)。三组投机解码测试都使用这份草稿，主模型均取自 nerkyor。

我们按张量名核对了 [Q4_K_M 原始助手](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink/tree/3e1508a670e83a619ee9b7d932455bfc4b752ede/GGUF) 与 FFN Q2_K 文件。81 个张量中，18 个 Q4_K 与 2 个 Q6_K 前馈层权重变为 Q2_K，另外 61 个张量的原始字节一致。文件从 1,645,665,408 降至 1,096,904,832 字节，节省 **548,760,576 字节（33.35%）**。这是文件大小之差，实际共享内存占用还包括工作区、缓存和其他开销。

## 3. llama.cpp 与 ggml 社区

[上游 b13681](https://github.com/ggml-org/llama.cpp/releases/tag/b13681) 已经能够通过 Vulkan 运行此模型和草稿。以下列出与这套配置直接相关的部分工作，合并记录还包含共同作者、审阅者和测试者。

| 贡献者与代码记录 | 上游已经实现的能力 |
|---|---|
| [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) 及 ggml 社区 | GGUF 加载、张量计算、量化算子、KV 缓存、提示复用、服务接口及 CPU/GPU 调度 |
| [0cc4m、SlyEcho 等，#2059](https://github.com/ggml-org/llama.cpp/pull/2059) · [#16536](https://github.com/ggml-org/llama.cpp/pull/16536) | Vulkan 后端及 K-quant 矩阵乘法 |
| [remyoudompheng，#11595](https://github.com/ggml-org/llama.cpp/pull/11595) · [LaurentZuijdwijk，#27449](https://github.com/ggml-org/llama.cpp/pull/27449) · [anpao47，#34104](https://github.com/ggml-org/llama.cpp/pull/34104) | IQ 系列矩阵向量乘法、批量 IQ3_S 与打包计算，支撑低比特权重的 GPU 推理 |
| [Pedro Cuenca 等，#26841](https://github.com/ggml-org/llama.cpp/pull/26841) | Muse Glimmer 架构接入 |
| [Ruixiang Wang、Kashif Rasul 等，#22105](https://github.com/ggml-org/llama.cpp/pull/22105) · [#32016](https://github.com/ggml-org/llama.cpp/pull/32016) | DFlash 推理与后续重构 |
| [Zihan Zhang、Jian Chen 等，#27342](https://github.com/ggml-org/llama.cpp/pull/27342) · [Xuan-Son Nguyen 等，#27816](https://github.com/ggml-org/llama.cpp/pull/27816) | DFlash2 的局部卷积、候选选择与框架集成 |
| [am17an，#35642](https://github.com/ggml-org/llama.cpp/pull/35642) | 在目标设备上收集 DFlash 所需特征，已包含在对照使用的上游提交中 |

本轮没有逐个撤销这些上游提交。对它们可以确认实现内容和可用功能，不能给出一个个独立的 B390 提速百分比。

## 4. Xtopia（本项目）的 B390 引擎优化

| 阶段 | 在前述基础上做的工作 | 可查证的例子 |
|---|---|---|
| [固定草稿至 V3.1](history-v2-v35.md) | 比较 CPU、NPU 和 GPU 草稿，先按接受率退避，再用每轮实际成本调节长度。长文只为草稿构建尾部状态 | V2 读入 129,356 个词元的预填充从 593.24 降至 537.56 秒。另一次交错测试中，恢复缓存后四次检索从 64.35 降至 29.06 秒 |
| [V3.2 至 V3.5.1](history-v2-v35.md#v32-合并无缓存预填充) | 重排前馈层权重，把草稿移到 B390，加入动态词表和 FFN Q2_K 量化 | C++ LRU 生成从 V3.2 Pair 的 11.78 到 V3.3 的 24.99，再到 V3.4 的约 26.6 tps。计算路径和内核同时变动 |
| [V3.6 至 V4.1](history-v36-v41.md) | 比较 NPU 分工与纯 GPU，调整提交粒度、矩阵分块和权重解包，修复共享内存竞争 | V3.8 纯 GPU 比 18 层 NPU 辅助少用 4.08 秒读入 32K。另一组 8K 冷预填充中位数从 V3.8 的 19.850 秒降到 V3.9.8 的 15.716 秒 |
| [V4.2 至 V4.7r](history-v42-v47.md) | 优化量化矩阵和分块注意力，修复草稿计算与缓存干扰。筛掉额外前馈权重和不划算的融合 | V4.6j 到 V4.7r 的 128K 预填充从 291.20 秒降到 251.11 秒。同组关闭新版预填充内核时，追问生成更快 |
| [V4.8 至 V5.1](history-v48-v51.md) | 错开矩阵读取顺序，使用整数点积，分开处理长前缀与掩码尾块 | V5.0 到 V5.1 的 127,178 词元首轮预填充从 235.53 秒降到 222.43 秒。第二轮大部分内容已缓存，预填充仅省 21 毫秒 |
| [V5.2 至 V5.5](history-v52-v56.md) | 针对局部代码改写和中文编辑复用原文，按实际验证结果回退，对中文后续位置校准 | 与内部 V5.4 对比，V5.5 九次中文编辑合计快 5.5%，留出续写慢 0.4%。[V5.6 的实验选择器](history.md#v56-为什么没有合入)未合入 |
| 公开 v1.0.0 | 冻结 V5.5 策略，统一上游补丁与 Vulkan 构建，整理启动器、内存保护、权重校验与测试 | 29 项服务回归与原封板配置的输出摘要一致。公开工程整理没有独立的速度增幅 |
| 公开 v1.0.1 | 使用上游的词元偏置与停止串机制，修复单行原始补全意外进入下一轮消息的问题 | [复测记录](benchmark.md)单列输出格式、停止条件和计时。模型和草稿权重没有变化 |

原版和本项目在相同 B390 上的实测见[运行时对照](benchmark.md)。跨代历史差值不能相加或相乘，也不能用单一任务的最好成绩代替整机表现。

[授权范围与署名](../NOTICE.md) · [Meta Muse 使用政策](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md)

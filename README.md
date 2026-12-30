# coder393-on-intel-arc-b390

这是 **Muse Glimmer 1.5 30B Coder393 的配套 Windows 推理引擎**，专为 **Intel Arc B390** 调优了 Vulkan 计算内核和 DFlash2 投机解码。

[快速开始](#快速开始) · [实测与复现](docs/benchmark.md) · [贡献与成效](docs/credits.md) · [文档索引](docs/README.md) · [English](docs/english.md)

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

同机单轮实测，32K 窗口，温度 0。中文编辑通过率为官方版 1/2、本项目 2/2，输出长度不同。续写仅测速。[测试条件、接受率与完整结果](docs/benchmark.md)

## 这些收益来自哪里

| 贡献者 | 工作与成效 |
|---|---|
| Meta Superintelligence Labs、nerkyor | Muse Glimmer 提供模型架构。nerkyor 完成 Coder393 后训练与 GGUF 量化。作者的 BF16 评测中，思考词元总量减少 37.5%，综合答对数 732 → 731 / 798 |
| DFlash 研究团队、Inco AI、llama.cpp 与 ggml 社区 | 并行草稿、主模型验证、Vulkan 量化计算、缓存和服务接口。仅用[官方程序](https://github.com/ggml-org/llama.cpp/releases/tag/b13681)，重构速度就从 7.19 提升到 28.67 tps |
| Xtopia（本项目） | 将草稿模型的 20 个前馈层权重重新量化为 Q2_K，文件缩小 **33.35%**，三组投机解码均使用这份草稿。针对 B390 优化矩阵和注意力内核，自适应调整草稿长度，复用原文片段并校准中文候选。重构速度较官方同上限高 **62%** |

[贡献者、原始论文与上游合并记录](docs/credits.md) · [历代优化与退化样例](docs/history.md) · [逐题数据](benchmarks/b390-32k/v1.0.1/README.md)

## 快速开始

**请将引擎与上方两份 GGUF 配套使用。** 默认策略按这组权重调优，换用其他模型或量化版本可能无法启用相同优化。下方命令会构建引擎，并下载、校验两份模型（共约 14.9 GB）。

需要 Windows x64、Intel Arc B390、Git、Python 3.10+、PowerShell 7.2+、Visual Studio C++ 桌面开发工具、CMake、Ninja 和 Vulkan SDK。详见[构建说明](engine/README.md)和[模型来源与许可](docs/models.md)。

```powershell
git clone https://github.com/Xtopia5616/coder393-on-intel-arc-b390.git
cd coder393-on-intel-arc-b390
pwsh -NoProfile -File .\engine\build.ps1 -Jobs 4
python -X utf8 -B scripts/models.py --download
.\start.cmd --check
.\start.cmd
```

已有权重可[指定路径](docs/models.md#使用已有文件)。服务就绪后在另一窗口运行 `python -X utf8 -B scripts/smoke.py`。客户端连接 `http://127.0.0.1:8093/v1`，编辑与重构建议设 `temperature = 0`。按 Ctrl+C 停止。

**v1.0.1** 沿用 V5.5 策略，默认单槽、128K、Q4_0 KV、内存提示缓存。可用物理内存低于 256 MiB 时停止推理。[参数和故障排查](docs/usage.md) · [测试与版本选择](docs/validation.md) · [更新记录](CHANGELOG.md)

## 授权

原创部分按 [MIT + No Capture 1.1](LICENSE) 公开源码。llama.cpp 和 ggml 保留[上游 MIT](licenses/llama.cpp.txt)。仓库不分发权重或运行库。[来源和授权范围](NOTICE.md)

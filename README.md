# coder393-on-intel-arc-b390

在 Windows 上用 **Intel Arc B390** 本地运行 **Muse Glimmer 1.5 30B Coder393**。最有优势的场景是保留大部分原文的代码重构和中文局部编辑。

[快速开始](#快速开始) · [实测与复现](docs/benchmark.md) · [贡献与成效](docs/credits.md) · [文档索引](docs/README.md) · [English](docs/english.md)

**v1.0.1** 修复了单行补全夹带角色标记的问题。原题复测从 **5/10 提升到 10/10**，另外 5 题仅计时。[已有版本升级](engine/README.md#从旧版本升级) · [补丁复测](benchmarks/b390-32k/v1.0.1/README.md)

## 同一台 B390 上，实际快多少

两道 Python 和 C++ 局部重构，四组返回的代码逐字一致。官方原版开启 DFlash2 并把草稿上限调至 15 后，合计等待从 **59.36 秒降到 17.11 秒**。在此基础上，本项目进一步降到 **10.43 秒**，少等 **39%**。

| 任务 | 官方无草稿 | 官方 DFlash2 上限 3 | 官方 DFlash2 上限 15 | 本项目 v1.0.1 |
|---|---:|---:|---:|---:|
| 代码局部重构，2 题均通过 | 7.19 | 15.83 | 28.67 | **46.32** |
| 中文局部编辑，2 题 | 7.23 | 15.99 | 29.90 | **52.98** |
| 中文续写，3 段各 64 词元 | 7.27 | 5.54 | 2.97 | **8.57** |
| 中文短答，2 题合计等待 | 3.93 秒 | 2.95 秒 | 3.85 秒 | **1.84 秒** |
| 长文查码，聊天接口 4 题总等待 | 56.79 秒 | 46.55 秒 | 65.57 秒 | **25.23 秒** |

前三行是生成速度（词元/秒）。同一主模型，三组草稿配置使用同一助手。官方版为未修改的 [llama.cpp b13681](https://github.com/ggml-org/llama.cpp/releases/tag/b13681)，3 是其草稿默认上限。同机 **32K 窗口、温度 0、单轮测试**，日常默认窗口为 128K。前三组为原始测量，项目版为补丁后同题复测。前四行用原始补全，最后一行用聊天接口，四组聊天都通过 4/4。

中文编辑中，三组原版均通过 1/2，项目版通过 2/2，输出长度不同。续写正文不同，未评价质量。若想比较相同正文，优先看代码重构。[查看接受率、失败复查与完整计时](docs/benchmark.md)

## 这些收益来自哪里

| 贡献者 | 工作与成效 |
|---|---|
| Meta Superintelligence Labs、nerkyor | Muse Glimmer 提供模型架构。nerkyor 完成 Coder393 后训练与 GGUF 量化。作者的 BF16 评测中，思考词元总量减少 37.5%，综合答对数 732 → 731 / 798 |
| DFlash 研究团队、Inco AI、llama.cpp 与 ggml 社区 | 并行草稿、主模型验证、Vulkan 量化计算、缓存和服务接口。仅用官方程序，重构生成就从 7.19 提升到 28.67 词元/秒 |
| Xtopia | 对配套草稿的 20 个前馈层权重重新量化，助手文件缩小 33.35%。全部草稿组共享这项成果 |
| 本项目的 B390 优化 | 调整 Vulkan 矩阵与注意力内核，按验证收益改变草稿长度，复用未修改的代码和中文片段，校准中文后续候选。重构生成较官方同上限高 **62%** |

[贡献者、原始论文与上游合并记录](docs/credits.md) · [历代优化与退化样例](docs/history.md) · [逐题数据](benchmarks/b390-32k/v1.0.1/README.md)

## 快速开始

准备 Windows x64、Intel Arc B390、Git、Python 3.10+、PowerShell 7.2+、Visual Studio C++ 桌面开发工具、CMake、Ninja 和 Vulkan SDK。两份模型约 14.9 GB，构建空间另计。先阅读[构建说明](engine/README.md)和[模型来源与许可](docs/models.md)。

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

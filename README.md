# coder393-on-intel-arc-b390

在 Windows 上用 **Intel Arc B390** 运行 Muse Glimmer 1.5 30B Coder393。基于 llama.cpp 的 Vulkan 后端，使用 DFlash2 投机解码，针对中文编辑、代码重构和多轮对话优化。

**v1.0.0** · [English](docs/english.md) · [构建指南](engine/README.md) · [模型与校验](docs/models.md) · [测试方法与结果](docs/validation.md) · [更新记录](CHANGELOG.md)

| 默认设置 | 值 |
|---|---|
| 接口 | OpenAI 兼容，`http://127.0.0.1:8093/v1`，单槽 |
| 上下文 | 131,072 个词元，包含输入、模板和输出 |
| 主模型 / 草稿 | Coder393 Q3 LynnStyle / 配套 DFlash2 FFN Q2_K |
| KV 缓存 | 主模型和草稿均为 Q4_0 |
| 提示缓存 | 1,024 MiB 内存，6 个上下文检查点。磁盘缓存需显式启用 |

## 快速开始

实测平台为 Windows x64 与 Intel Arc B390。准备好 Git、Python 3.10+、PowerShell 7.2+、Visual Studio C++ 桌面开发工具、CMake、Ninja 和 Vulkan SDK。建议使用短路径。首次编译还会获取上游源码和着色器依赖。请为两份模型预留约 14.9 GB 磁盘空间，编译目录另计。

```powershell
git clone https://github.com/Xtopia5616/coder393-on-intel-arc-b390.git
cd coder393-on-intel-arc-b390
.\start.cmd --dry-run
pwsh -NoProfile -File .\engine\build.ps1 -Jobs 4
```

确认[两份模型的来源与许可](docs/models.md)后，运行以下命令下载并核对 SHA-256。已有模型可直接[传入文件路径](docs/models.md#使用已有文件)，无需再次下载。

```powershell
python -X utf8 -B scripts/models.py --download
.\start.cmd --check
.\start.cmd
```

等服务就绪后，在另一个 PowerShell 窗口进入项目目录并验证中文问答。

```powershell
python -X utf8 -B scripts/smoke.py
```

服务空闲时按 Ctrl+C 正常停止。同一台机器建议只运行一个模型服务。低于 256 MiB 可用物理内存时，启动器停止推理。Windows 低内存通知会触发预警和更频繁的检查。这个阈值是停止条件，不能用来估算所需内存。

## 日常使用

| 命令 | 用途 |
|---|---|
| `.\start.cmd --version` | 查看本项目版本 |
| `.\start.cmd --context 32768 --port 8100` | 改成 32K 窗口与其他本机端口 |
| `.\start.cmd --disk-cache "$env:LOCALAPPDATA\Coder393\prompt-cache"` | 启用跨进程提示缓存，可能在本地保留可还原的输入内容 |
| `.\start.cmd --trace` | 调试候选、验证和复用行为，建议只用于非敏感输入 |

使用 `/v1/chat/completions` 时，每次发送完整对话，保持相同的前缀与消息顺序。稳定的系统提示和长文放在前面，短追问放在末尾。用响应中的 `timings.cache_n` 和 `timings.prompt_n` 检查复用量。第一次启动可能需要生成 Vulkan 管线缓存。

## 实现要点

- **显卡后端**　[着色器与调度](engine/src/ggml/src/ggml-vulkan/b390)为预填充和逐词解码分别选择内核。程序在构建时生成着色器，首次运行时在本机缓存管线。
- **中文和代码编辑**　[候选逻辑](engine/src/common)复用可匹配的原文片段，结合已验证结果决定是否暂停复用。中文近分校准仅作用于后续候选位置。主模型仍逐轮验证草稿。
- **版本边界**　[启动配置](launcher/profile.json)对应原实验版本 V5.5。历史变量名是程序接口的一部分。上游 llama.cpp 版本号与本项目的 [VERSION](VERSION) 独立。

[实机记录](docs/validation.md)中，九次中文局部编辑的合计生成速度从 42.46 提至 44.81 token/s。测试对照为上一版自定义策略，数据不能代表其他模型、显卡或所有任务。

## 授权

本项目原创部分采用 [MITNC-1.1](LICENSE)（MIT + No Capture），按源码公开方式发布。上游 llama.cpp 和 ggml 保留 [MIT 声明](licenses/llama.cpp.txt)。仓库不分发模型权重、运行库、缓存或本地请求记录。详见[来源和授权范围](NOTICE.md)。

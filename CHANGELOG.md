# 更新记录

## v1.0.2

- 增加[长文预填充速度对照](docs/benchmark.md#prefill)。Windows 包新增 `prefill-test.cmd`，可在已运行的本机服务上复测无缓存输入吞吐。
- 新增 [Xtopia Spellbreak Q3 合并版](https://huggingface.co/Xtopia/Muse-Glimmer-1.5-30B-Coder393-EfficientThink-Spellbreak-GGUF)。Windows 包提供 `download-spellbreak.cmd` 和 `start-spellbreak.cmd`，命令行使用 `--spellbreak`。原版仍为 `start.cmd` 的默认主模型。两个入口共用同一份草稿，下载器按所选主模型核对 SHA-256。
- 修复 Spellbreak 在部分单行补全中写完正文后继续重复要求的问题。正文开始前仍拦截过早出现的消息结束标记，开始后允许它结束本次输出。规则限于符合条件的原生单行贪心补全，原版、聊天与用户明确指定的采样约束保持原有行为。[复测记录](docs/validation.md#v102)
- 启动时显示所选模型，改进缺少模型及端口占用的提示。升级时将新版解压到新目录，可直接复用现有权重。[Windows 使用说明](docs/windows.md)

## v1.0.1

- 修复 B390 原生单行补全在正文前后插入新聊天轮次的问题。对适用请求，通过上游采样器抑制 Muse 的消息分隔符，并使用上游停止串处理新轮次。保留真正的 EOS 和 EOT。具体范围与退出方法见[使用说明](docs/usage.md#单行补全)。
- [相同请求复测](benchmarks/b390-32k/v1.0.1/README.md)中，可判分的原始补全由 5/10 提升至 10/10。原有 29 项 128K 服务回归全部通过，输出摘要不变。
- 新增[上游贡献与历史记录](docs/credits.md)、[文档索引](docs/README.md)和[四组实机对照](docs/benchmark.md)，提供合成题、逐题数据、复算和失败复查脚本。
- 启动器显式 `--check` 增查八个运行库，服务检查新增 `--expect-context`。草稿权重、Vulkan 内核、首位选择与日常参数保持不变。
- 在同一版本的 Release 增补 [Windows x64 免编译包](docs/windows.md)与 SHA-256 校验文件，内含引擎和 Python。从 v1.0.0 升级可直接解压到新目录，也可[重新构建服务](engine/README.md#从旧版本升级)。两种方式都能复用原有模型。

## v1.0.0

首个公开源码版本，对应封板的内部 v0.5.5 日常策略。版本从 1.0.0 独立编号，内部环境变量和头文件名保留原标识，方便复核已有参数。上游 llama.cpp 的构建号与项目版本分别记录。

- 从固定的 llama.cpp 源码构建 Windows x64 服务、CPU 后端和 Intel Arc B390 Vulkan 内核。
- 保留 DFlash2 草稿验证、中文候选校准、代码与中文片段复用，以及低收益时的回退逻辑。
- 将原本跨多个实验目录的参数收拢到一个启动器，提供本地模型校验、显式下载和运行检查。
- 日常设置使用 128K 窗口、单槽、内存提示缓存与 256 MiB 可用物理内存停止线。
- 保留原有首位选择。v0.5.6 的学习型首位选择器不在此版本中。

[验证记录](docs/validation.md) · [授权范围](NOTICE.md)

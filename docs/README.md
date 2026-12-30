# 文档导航

[项目首页](../README.md) · [English](english.md) · [版本记录](../CHANGELOG.md)

## 先看结果

| 想了解什么 | 从这里开始 |
|---|---|
| 模型、量化、草稿算法、推理引擎分别是谁做的 | [贡献与成效](credits.md)，含模型卡、研究团队、关键合并记录和可核对的指标 |
| 和官方原版相比，哪些场景更快，哪些会答错 | [四组实机对照](benchmark.md)，含复测命令、局限和错误复查 |
| 自己复算速度、首字延迟和接受率 | [数据与完整表格](../benchmarks/b390-32k/v1.0.1/README.md) · [合成题与判分规则](../scripts/workloads.py) |
| 早期优化如何演进，为什么选 V5.5 | [早期原型至 V5.6 逐版记录](history.md) · [V5.6 取舍与发布验证](validation.md) |

## 在 B390 上运行

1. 推荐[下载 Windows 免编译包](windows.md)，包内自带引擎和 Python。开发者也可[从源码构建](../engine/README.md)。
2. [准备两份 GGUF](models.md)，核对来源、许可证、文件大小和 SHA-256。
3. [启动和接入客户端](usage.md)，配置端口、窗口、缓存，检查是否触发自动策略。
4. [检查安装与回归测试](validation.md)。如需测性能，先关闭已启动的服务，再按[实测步骤](benchmark.md)执行。

## 按版本查优化记录

| 阶段 | 主线 |
|---|---|
| [早期原型至 V3.5.1](history-v2-v35.md) | 草稿退避、长文缓存、V3.2 三个分支、GPU 草稿与词表 |
| [V3.6 至 V4.1](history-v36-v41.md) | NPU 与纯 GPU 对照、V3.9 分阶段内核筛选和 512 词元微批 |
| [V4.2 至 V4.7r](history-v42-v47.md) | 验证宽度、量化实验、注意力和缓存正确性 |
| [V4.8 至 V5.1](history-v48-v51.md) | 矩阵访存、整数点积、前缀和尾块分开处理 |
| [V5.2 至 V5.6](history-v52-v56.md) | 短追问、代码与中文复用、候选重排和首位选择 |
| [从实验编号查现行配置](history.md#今天还保留了哪些改动) | 保留了哪些策略，以及它们对应的代码和开关 |

## 查实现与授权

- [启动器](../launcher/run.py) · [默认参数](../launcher/profile.json) · [内存保护](../launcher/ram_guard.py)
- [候选选择与片段复用](../engine/src/common) · [B390 Vulkan 内核](../engine/src/ggml/src/ggml-vulkan/b390)
- [来源和授权范围](../NOTICE.md) · [本项目 MITNC-1.1](../LICENSE) · [上游 MIT](../licenses/llama.cpp.txt)

公开版 **v1.0.1** 沿用内部 **V5.5** 日常策略，固定在 **llama.cpp b13681** 上。三个编号分别指项目版本、实验配置和上游构建。已有 v1.0.0 的用户可以[解压新版并复用权重](windows.md)或[从源码升级](../engine/README.md#从旧版本升级)。

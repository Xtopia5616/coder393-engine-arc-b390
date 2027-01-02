# 文档导航

[项目首页](../README.md) · [English](english.md) · [版本记录](../CHANGELOG.md)

## 先看结果

| 想了解什么 | 从这里开始 |
|---|---|
| 模型、量化、草稿算法、推理引擎分别是谁做的 | [贡献与成效](credits.md)，含模型卡、研究团队、关键合并记录和可核对的指标 |
| 和官方原版相比，哪些场景更快，哪些会答错 | [四组实机对照](benchmark.md)，含复测命令、局限和错误复查 |
| 同时运行几个代码任务，单槽、双槽与四槽如何选 | [并发模式](concurrency.md) · [rc.6 单会话开销与多任务对照](../benchmarks/b390-parallel/rc6/README.md) · [rc.5 长提示](../benchmarks/b390-parallel/rc5/README.md) |
| 自己复算速度、首字延迟和接受率 | [数据与完整表格](../benchmarks/b390-32k/v1.0.1/README.md) · [合成题与判分规则](../scripts/workloads.py) |
| 早期优化如何演进，为什么选 v0.5.5 | [历史实验](history.md) · [选型与发布验证](validation.md) |

## 在 B390 上运行

1. [选择 Windows 免编译包](windows.md)。单槽正式版为 v1.0.2，多槽预发布版为 [v1.1.0-rc.6](https://github.com/Xtopia5616/coder393-engine-arc-b390/releases/tag/v1.1.0-rc.6)。后者可与 [Suite 代码工作台](https://github.com/Xtopia5616/coder393-suite-arc-b390/releases/tag/v0.1.3) 配套使用。开发者也可[从源码构建](../engine/README.md)。
2. [选择主模型和共用草稿](models.md)，核对来源、许可证、文件大小和 SHA-256。默认使用 nerkyor 原版，可用 `--spellbreak` 切换到 Xtopia 合并版。
3. [启动和接入客户端](usage.md)，配置端口、窗口、缓存，了解两版的[单行补全规则](usage.md#单行补全)。
4. [检查安装与回归测试](validation.md)。如需测性能，先关闭已启动的服务，再按[实测步骤](benchmark.md)执行。

## 优化记录

[实验记录与现行策略](history.md)汇总了从早期草稿到中文候选校准的实验，列出各项取舍、对应代码和启动开关。

## 查实现与授权

- [启动器](../launcher/run.py) · [默认参数](../launcher/profile.json) · [内存保护](../launcher/ram_guard.py)
- [候选选择与片段复用](../engine/src/common) · [B390 Vulkan 内核](../engine/src/ggml/src/ggml-vulkan/b390)
- [来源和授权范围](../NOTICE.md) · [本项目 MITNC-1.1](../LICENSE) · [上游 MIT](../licenses/llama.cpp.txt)

单槽正式版 **v1.0.2** 沿用内部 **v0.5.5** 日常策略，固定在 **llama.cpp b13681** 上。三个编号分别指项目版本、实验配置和上游构建。旧版用户可以[解压新版并复用权重](windows.md)或[从源码升级](../engine/README.md#从旧版本升级)。 [v1.0.0 到 rc.6 的更新与实测](../README.md#从单槽正式版到多槽并发)

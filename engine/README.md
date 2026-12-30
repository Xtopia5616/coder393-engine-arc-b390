# Coder393 on Intel Arc B390 · 推理后端

部署时可直接使用 [Windows x64 免编译包](../docs/windows.md)。下面的构建步骤适用于开发和自行编译。

**这套引擎与 [Coder393 Q3_LynnStyle 主模型和 DFlash2 FFN Q2_K 草稿模型](../docs/models.md)配套使用。** 原版和 Spellbreak 合并版共用一份草稿。启动时，引擎会检查 GPU、两份模型的架构和推理参数。日志出现 `b390-profile match=1 auto=1` 表示 B390 自动策略已启用。校验原版权重请运行 `python -X utf8 -B scripts/models.py`，合并版追加 `--spellbreak`。

这里提供 Windows x64 的 C++、GLSL 源码与构建脚本。公开版沿用本地封板的推理策略。文档用 `v0.x` 标识内部实验。源码和日志保留原有标识，例如 `v33` 对应 v0.3.3，`v55` 对应 v0.5.5。项目版本见 [VERSION](../VERSION)。

## 从源码构建

使用 PowerShell 7.2 或更高版本。安装 Git、Python 3.10+、CMake 3.22.1 或更高版本、Ninja、Visual Studio 的“使用 C++ 的桌面开发”工作负载和 Windows x64 Vulkan SDK。Visual Studio 附带的 Ninja 可以直接使用。建议在较短的工作目录下构建，以免嵌套依赖的文件名超出 Windows 路径上限。已有源码时，在仓库根目录执行下面的最后一行即可。

```powershell
git clone https://github.com/Xtopia5616/coder393-engine-arc-b390.git
cd coder393-engine-arc-b390
pwsh -NoProfile -File .\engine\build.ps1 -Jobs 4
```

脚本会从 [ggml-org/llama.cpp 的 b13681 版本](https://github.com/ggml-org/llama.cpp/tree/1d113fe07aaf9ab8cd2348b386df10c6df711374) 获取源码，核对提交号 `1d113fe07aaf9ab8cd2348b386df10c6df711374`，应用 [补丁](llama.cpp.patch)，再复制 [新增源码](src)。首次构建需要联网。上游 CMake 按[固定版本与文件摘要](https://github.com/ggml-org/llama.cpp/blob/1d113fe07aaf9ab8cd2348b386df10c6df711374/ggml/src/ggml-vulkan/cmake/shaderc/sources.json)获取并编译 Shaderc、glslang 和 SPIRV-Tools 等依赖。项目自带的生成器使用 Shaderc API，无需单独执行 `glslc`。

脚本自动查找 MSVC x64 工具链，使用 Ninja 和 CMake Release 构建服务器、Vulkan 和 AVX2 CPU 后端，将服务器与八个 DLL 复制到 `runtime/`，最后执行 `llama-server.exe --version`。构建前请退出正在使用该输出目录的服务。构建过程不下载或加载模型。程序打印的上游构建号可能与这里的项目版本不同。

| 参数 | 用途 |
|---|---|
| `-PrepareOnly` | 只生成 `build/llama.cpp`，适合检查补丁 |
| `-ConfigureOnly` | 完成 CMake 配置，尚未开始编译 |
| `-WorkDir .\build\check` | 自定义工作目录，源码和构建文件分别放进其 `llama.cpp` 与 `cmake` 子目录 |
| `-RuntimeDir .\runtime\check` | 自定义程序输出目录 |
| `-Jobs 2` | 限制并行编译任务数量，减轻内存压力 |

可以重复调用。若已有源码的提交号、补丁或新增文件与本次构建冲突，脚本会停止。选择另一个 `-WorkDir` 可以保留原有工作树。

## 从旧版本升级

v1.1.0 候选版可并排安装。启动器在请求多槽时优先选择 `runtime/parallel`。单槽仍使用 `runtime` 下的程序。两处都要使用完整的运行库，勿混用不同构建的 DLL。

```powershell
pwsh -NoProfile -File .\engine\build.ps1 -WorkDir .\build\parallel -RuntimeDir .\runtime\parallel -Jobs 4
.\start-spellbreak.cmd --slots 2 --check
```

本次构建会在运行库旁写入 `VERSION`。如果保留旧运行库，且已确认其版本，可将原来的版本文件放进对应的 `runtime` 目录，启动横幅就能同时显示运行库和启动器版本。[多槽限制与测试](../docs/concurrency.md)

也可[下载 v1.0.2 免编译包](../docs/windows.md)，解压到新目录后用 `--model` 和 `--draft` 复用原有权重，无需本地编译。

v1.0.2 的 [Spellbreak 单行补全修复](../docs/usage.md#单行补全)需要新版采样器和服务端补丁。只替换启动脚本或查看 `--version` 不能确认运行库已升级。请先退出服务，使用一个新工作目录。下面的命令把新运行库放在独立目录，保留原有的 `runtime` 以便回退。

```powershell
pwsh -NoProfile -File .\engine\build.ps1 -WorkDir .\build\v102 -RuntimeDir .\runtime\v102
.\start.cmd --server .\runtime\v102\llama-server.exe --check
.\start.cmd --server .\runtime\v102\llama-server.exe
```

上面两条 `start.cmd` 命令默认使用原版。使用合并版时，两条命令均追加 `--spellbreak`。服务就绪后另开窗口执行 `python -X utf8 -B scripts/check_lines.py` 检查单行补全。

后续启动仍需指定同一 `--server`，实测脚本也接受此参数。若要安装到默认位置，先备份旧运行库，在上述构建命令中去掉 `-RuntimeDir .\runtime\v102`。回退到 [v1.0.1](https://github.com/Xtopia5616/coder393-engine-arc-b390/releases/tag/v1.0.1) 或 [v1.0.0](https://github.com/Xtopia5616/coder393-engine-arc-b390/releases/tag/v1.0.0) 时，请使用同版源码和整套运行库，避免混用 DLL。

## 复用已有依赖

已有兼容的 Vulkan 头文件和 x64 导入库时，可用 `-VulkanInclude` 和 `-VulkanLibrary` 指定路径。若已有匹配的 MSVC Release 版 Shaderc 静态库，`-ShadercRoot` 可指向上游编译产生的 `vk-shaderc` 目录。该目录应含 `include/shaderc/shaderc.h`、SPIR-V 依赖头文件与 `lib/Release/shaderc_combined.lib`。三个选项可独立使用。以下为示例路径。

```powershell
pwsh -NoProfile -File .\engine\build.ps1 -Jobs 4 `
  -VulkanInclude .\deps\vulkan\include `
  -VulkanLibrary .\deps\vulkan\lib\vulkan-1.lib `
  -ShadercRoot .\deps\vk-shaderc
```

## 制作 Windows 发行包

维护者在完整的 Release 构建后，从 [Python 官方](https://www.python.org/downloads/release/python-31411/) 下载 `python-3.14.11-embed-amd64.zip`，将原始压缩包放入 `build/`。保留构建工作目录，并确保 `runtime/` 里的九个文件与本次构建相同。在仓库根目录执行以下命令。

```powershell
python -X utf8 -B scripts/package_windows.py --build .\build --out .\dist
```

`--build` 对应构建时的 `-WorkDir`。脚本核对嵌入式 Python 包的 SHA-256、运行库内容和依赖许可文件，按文件清单生成 ZIP、包内 `SHA256SUMS.txt` 和包外 `.zip.sha256`。重复打包时请指定新的输出目录。发布前按[免编译部署](../docs/windows.md)用解压后的文件启动和检查服务。

## 源码范围

- [服务策略](src/tools/server)和[候选选择](src/common)与补丁中的 DFlash2、采样及上下文改动配套使用。校准和切换由仓库的启动器完成。
- [Vulkan 实现](src/ggml/src/ggml-vulkan/b390)包括管线缓存、算子调度、18 组生成器及其 GLSL 输入。构建时生成 SPIR-V 头文件，仓库不携带生成的二进制数据。
- 本地封板采用独立构建的 Vulkan DLL 和多种历史 CPU DLL。这里把服务与 Vulkan 合并到同一源码树，从源码生成一个 AVX2 CPU 后端。未启用的 OpenVINO NPU 试验模块以及本地硬编码路径已移除。硬件、驱动和工具链差异可能影响生成速度与输出。

本仓库的原创改动按 [MITNC-1.1](../LICENSE) 提供可查看源码的授权。上游 llama.cpp 及补丁所含上游原文保留 [MIT 许可](../licenses/llama.cpp.txt)。构建时单独取得的第三方依赖各自保留原有许可。

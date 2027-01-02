# Windows 免编译部署

[项目首页](../README.md) · [配套模型](models.md) · [客户端与温度](usage.md) · [源码构建](../engine/README.md)

## 1. 下载并解压

| 版本 | Windows x64 附件 | 解压后的引擎目录 |
|---|---|---|
| [v1.0.2 正式版](https://github.com/Xtopia5616/coder393-engine-arc-b390/releases/tag/v1.0.2) · 单槽 | [ZIP](https://github.com/Xtopia5616/coder393-engine-arc-b390/releases/download/v1.0.2/coder393-on-intel-arc-b390-v1.0.2-windows-x64.zip) · [SHA-256](https://github.com/Xtopia5616/coder393-engine-arc-b390/releases/download/v1.0.2/coder393-on-intel-arc-b390-v1.0.2-windows-x64.zip.sha256) | `coder393-b390-v1.0.2` |
| [v1.1.0-rc.6 预发布](https://github.com/Xtopia5616/coder393-engine-arc-b390/releases/tag/v1.1.0-rc.6) · 单、双、四槽 | [ZIP](https://github.com/Xtopia5616/coder393-engine-arc-b390/releases/download/v1.1.0-rc.6/coder393-engine-arc-b390-v1.1.0-rc.6-windows-x64.zip) · [SHA-256](https://github.com/Xtopia5616/coder393-engine-arc-b390/releases/download/v1.1.0-rc.6/coder393-engine-arc-b390-v1.1.0-rc.6-windows-x64.zip.sha256) | `coder393-engine-arc-b390` |

选择一行，下载 ZIP 和同名的 `.sha256` 文件。GitHub 的 `Source code` 压缩包只含源码。搭配 [Suite v0.1.3](https://github.com/Xtopia5616/coder393-suite-arc-b390/releases/tag/v0.1.3) 时，选 rc.6，将两个 ZIP 解压到同一个父目录下，保留各自的目录名。

- 适用环境为 Windows x64、Intel Arc B390、支持 Vulkan 的 Intel 显卡驱动和 [Microsoft Visual C++ v14 x64 运行库](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist?view=msvc-170)。若缺少 `VCOMP140.dll`、`MSVCP140.dll` 或 `VCRUNTIME140.dll`，请安装[微软 x64 运行库](https://aka.ms/vc14/vc_redist.x64.exe)。
- ZIP 约 28 MB，包含服务程序、八个 DLL、[嵌入式 Python 3.14.11](https://www.python.org/downloads/release/python-31411/)、启动脚本和许可文件。无需另装 Python、Git、Visual Studio、CMake、Ninja、PowerShell 7 或 Vulkan SDK。
- 完整解压到可写的本地 NTFS 目录，保留子目录结构。解压后约 75 MB。一个主模型和共用草稿另需约 14.9 GB，两版主模型和共用草稿合计约 28.7 GB。升级时建议使用新目录，避免混用不同版本的 DLL。

可在下载目录中打开 PowerShell，使用以下命令核对 ZIP。

```powershell
# 以预发布版为例。正式版请换成对应的文件名。
$zip = '.\coder393-engine-arc-b390-v1.1.0-rc.6-windows-x64.zip'
$expected = ((Get-Content -LiteralPath "$zip.sha256" -Raw) -split '\s+')[0]
if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $expected) { throw 'ZIP checksum mismatch' }
```

## 2. 准备配套模型

先阅读[模型来源与许可](models.md)。进入上表对应的引擎目录，选一行，先双击下载脚本，再双击对应启动脚本。

| 主模型 | 下载和校验 | 启动 | 主模型路径 |
|---|---|---|---|
| nerkyor 原版（默认） | `download-models.cmd` | `start.cmd` | `models\target.gguf` |
| Xtopia Spellbreak 合并版 | `download-spellbreak.cmd` | `start-spellbreak.cmd` | `models\spellbreak.gguf` |

两版共用 `models\draft.gguf`（DFlash2 FFN Q2_K）。下载脚本核对已有文件的大小和 SHA-256，只从 Hugging Face 下载缺少的文件。下载中断后，已校验的文件可以保留，未完成的单个文件需要重新下载。Spellbreak 已合并 LoRA，无需再下载适配器。

已有模型放在其他目录时，可跳过双击步骤，直接指定路径。下面以原版为例。合并版的两条命令都需加 `--spellbreak`，参见[自定义路径示例](models.md#使用已有文件)。

```powershell
$target = 'D:\GGUF\target.gguf'
$draft = 'D:\GGUF\draft.gguf'
.\python\python.exe -X utf8 -B scripts/models.py --model $target --draft $draft
.\start.cmd --model $target --draft $draft
```

## 3. 启动与检查

`start-spellbreak.cmd` 等同于 `.\start.cmd --spellbreak`。一次只启动一个服务。等待日志出现 `b390-profile match=1 auto=1` 且服务就绪，在同一目录另开终端运行以下命令。

```powershell
.\smoke-test.cmd
```

默认单槽窗口应为 `131072`，答案为 `96`，停止原因为 `stop`。客户端 API 基址为 `http://127.0.0.1:8093/v1`。使用 rc.6 时，`.\start-spellbreak.cmd --slots 2` 每槽 65,536 词元，`--slots 4` 每槽 32,768 词元。详见[并发用法](concurrency.md)。切换模型或槽数前，在服务窗口按 Ctrl+C 并等待退出。若物理内存紧张，重新启动时可追加 `--context 32768`。低于 256 MiB 可用物理内存时，启动器停止推理。

**温度随请求设置。** 客户端省略 `temperature` 时，配套主模型默认使用 1.0。服务检查显式使用 0，方便对照输出。[查看温度与采样说明](usage.md#温度与采样)

## 更多命令

| 命令 | 用途 |
|---|---|
| `.\start.cmd --check` | 离线检查运行文件、原版及草稿的 GGUF 文件头。合并版追加 `--spellbreak` |
| `.\python\python.exe -X utf8 -B scripts/models.py` | 离线核对原版和草稿的 SHA-256。合并版追加 `--spellbreak` |
| `.\prefill-test.cmd --runs 3` | [预填充测速](benchmark.md#prefill)，每次新读入 9,507 词元，服务需已启动 |
| `.\smoke-test.cmd --port 8100` | 检查改用 8100 端口的服务 |
| `.\python\python.exe -X utf8 -B scripts/check_lines.py` | 对运行中的本机服务执行单行补全检查 |

若提示缺少 `vulkan-1.dll` 或没有找到 B390，请检查 Intel GPU 驱动。其他问题见[故障排查](usage.md#常见问题)。

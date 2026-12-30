# Windows 免编译部署

[项目首页](../README.md) · [配套模型](models.md) · [客户端与温度](usage.md) · [源码构建](../engine/README.md)

## 1. 下载并解压

下载 **[v1.0.1 Windows x64 ZIP](https://github.com/Xtopia5616/coder393-on-intel-arc-b390/releases/download/v1.0.1/coder393-on-intel-arc-b390-v1.0.1-windows-x64.zip)** 和 [SHA-256 校验文件](https://github.com/Xtopia5616/coder393-on-intel-arc-b390/releases/download/v1.0.1/coder393-on-intel-arc-b390-v1.0.1-windows-x64.zip.sha256)。在 [Release 页面](https://github.com/Xtopia5616/coder393-on-intel-arc-b390/releases/tag/v1.0.1)手动选择时，选文件名以 `windows-x64.zip` 结尾的附件。GitHub 自动生成的 `Source code` 压缩包只含源码。

- 适用环境为 Windows x64、Intel Arc B390、支持 Vulkan 的 Intel 显卡驱动和 [Microsoft Visual C++ v14 x64 运行库](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist?view=msvc-170)。若缺少 `VCOMP140.dll`、`MSVCP140.dll` 或 `VCRUNTIME140.dll`，请安装[微软 x64 运行库](https://aka.ms/vc14/vc_redist.x64.exe)。
- ZIP 约 28 MB，包含服务程序、八个 DLL、[嵌入式 Python 3.14.11](https://www.python.org/downloads/release/python-31411/)、启动脚本和许可文件。无需另装 Python、Git、Visual Studio、CMake、Ninja、PowerShell 7 或 Vulkan SDK。
- 完整解压到可写的本地 NTFS 目录，保留子目录结构。解压后约 75 MB，两份 GGUF 另需约 14.9 GB。升级时建议使用新目录，避免混用不同版本的 DLL。

可在下载目录中打开 PowerShell，使用以下命令核对 ZIP。

```powershell
$zip = '.\coder393-on-intel-arc-b390-v1.0.1-windows-x64.zip'
$expected = ((Get-Content -LiteralPath "$zip.sha256" -Raw) -split '\s+')[0]
if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $expected) { throw 'ZIP checksum mismatch' }
```

## 2. 准备配套模型

先阅读[两份模型的来源与许可](models.md)。进入解压后的 `coder393-b390-v1.0.1` 文件夹，双击 `download-models.cmd`。脚本从 Hugging Face 下载缺失的文件并核对大小及 SHA-256。下载中断后，已校验的文件可以保留，未完成的单个文件需要重新下载。

| 角色 | 版本 | 默认路径 |
|---|---|---|
| 主模型 | nerkyor 的 Coder393 Q3_LynnStyle | `models\target.gguf` |
| 草稿模型 | Xtopia 的配套 DFlash2 FFN Q2_K | `models\draft.gguf` |

已有文件可按表中名称放置后运行 `download-models.cmd` 核对。也可直接指定原路径，避免移动或复制。以下命令在解压目录中执行，路径请换成实际值。

```powershell
$target = 'D:\GGUF\target.gguf'
$draft = 'D:\GGUF\draft.gguf'
.\python\python.exe -X utf8 -B scripts/models.py --model $target --draft $draft
.\start.cmd --model $target --draft $draft
```

## 3. 启动与检查

若使用默认路径，双击 `start.cmd`。若已用上面的自定义路径启动，只保留这一个进程。等待日志出现 `b390-profile match=1 auto=1` 且服务就绪，在同一目录另开终端运行以下命令。

```powershell
.\smoke-test.cmd
```

默认窗口应为 `131072`，答案为 `96`，停止原因为 `stop`。客户端 API 基址为 `http://127.0.0.1:8093/v1`。在服务窗口按 Ctrl+C 正常停止。若物理内存紧张，可关停服务后运行 `.\start.cmd --context 32768`。低于 256 MiB 可用物理内存时，启动器停止推理。

**温度随请求设置。** 客户端省略 `temperature` 时，配套主模型默认使用 1.0。服务检查显式使用 0，方便对照输出。[查看温度与采样说明](usage.md#温度与采样)

## 更多命令

| 命令 | 用途 |
|---|---|
| `.\start.cmd --check` | 离线检查运行文件与 GGUF 文件头 |
| `.\python\python.exe -X utf8 -B scripts/models.py` | 核对默认位置的两份权重，不下载 |
| `.\smoke-test.cmd --port 8100` | 检查改用 8100 端口的服务 |
| `.\python\python.exe -X utf8 -B scripts/check_lines.py` | 对运行中的本机服务执行单行补全检查 |

若提示缺少 `vulkan-1.dll` 或没有找到 B390，请检查 Intel GPU 驱动。其他问题见[故障排查](usage.md#常见问题)。

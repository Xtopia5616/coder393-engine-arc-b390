Coder393 on Intel Arc B390 | Windows x64 | Vulkan + DFlash2

在可写的本地 NTFS 目录完整解压。保留子目录结构。本包自带 Python 和编译好的引擎。
需要 Intel Arc B390 的 Vulkan 驱动以及 Microsoft Visual C++ v14 x64 运行库。
缺少 MSVCP140、VCRUNTIME140 或 VCOMP140 时，从微软安装最新版并重新启动程序。
https://aka.ms/vc14/vc_redist.x64.exe

1. 准备模型
   请先阅读来源与条款。两份 GGUF 共约 14.9 GB，单独下载。
   https://github.com/Xtopia5616/coder393-on-intel-arc-b390/blob/main/docs/models.md
   双击 download-models.cmd 自动下载并核对 SHA-256。
   已有同版权重时，可以放入 models 目录并分别命名为 target.gguf 和 draft.gguf。
   也可以用下面的路径参数直接复用已有文件，无需复制。
   .\start.cmd --model "D:\GGUF\target.gguf" --draft "D:\GGUF\draft.gguf"

2. 运行和停止
   双击 start.cmd。默认窗口为 128K，单槽，内存提示缓存，只监听本机。
   在另一个终端进入解压目录，运行 .\smoke-test.cmd，预期答案为 96。
   客户端的 OpenAI 兼容基址为 http://127.0.0.1:8093/v1
   用 Ctrl+C 停止。物理内存紧张时可改用 .\start.cmd --context 32768
   可用物理内存低于 256 MiB 时推理服务会停止。

3. 温度
   配套主模型的默认温度为 1.0。客户端传入的 temperature 参数优先。
   复现基准或使用原文复用与中文候选校准时，在推理请求里设 temperature = 0。

Windows quick start
   Extract the complete ZIP to a writable NTFS folder. Read the model terms linked above.
   Run download-models.cmd once, then start.cmd. Run smoke-test.cmd in a second terminal.
   This package includes the inference runtime and embedded Python. The paired model
   weights, Intel Vulkan driver and Visual C++ v14 x64 Redistributable are separate.

Project and licenses
   Project source and documentation
   https://github.com/Xtopia5616/coder393-on-intel-arc-b390
   See LICENSE and NOTICE.md for the project's license and attribution.
   See licenses/third-party for runtime dependencies and python/LICENSE.txt for
   the official embedded Python distribution and its additional terms.
   https://www.python.org/downloads/release/python-31411/

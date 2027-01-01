Coder393 on Intel Arc B390 | Windows x64 | Vulkan + DFlash2

在可写的本地 NTFS 目录完整解压。保留子目录结构。本包自带 Python 和编译好的引擎。
需要 Intel Arc B390 的 Vulkan 驱动以及 Microsoft Visual C++ v14 x64 运行库。
缺少 MSVCP140、VCRUNTIME140 或 VCOMP140 时，从微软安装最新版并重新启动程序。
https://aka.ms/vc14/vc_redist.x64.exe

1. 选择主模型
   请选择一组，先双击下载脚本，校验成功后再双击对应的启动脚本。

   原版         download-models.cmd      → start.cmd
   Spellbreak   download-spellbreak.cmd  → start-spellbreak.cmd

   每组约 14.9 GB，下载前请先阅读模型来源与条款。
   https://github.com/Xtopia5616/coder393-engine-arc-b390/blob/main/docs/models.md
   两组可以同时保存在 models 目录，共用 draft.gguf，同时保留共约 28.7 GB。
   原版主模型为 target.gguf，Spellbreak 主模型为 spellbreak.gguf，后者已合并 LoRA。
   下载脚本只下载缺失的文件并校验 SHA-256。已有同版权重也可直接指定路径。
   .\start.cmd --model "D:\GGUF\target.gguf" --draft "D:\GGUF\draft.gguf"
   .\start-spellbreak.cmd --model "D:\GGUF\spellbreak.gguf" --draft "D:\GGUF\draft.gguf"

2. 运行和停止
   一次只运行一组。若要切换，请先按 Ctrl+C，等待服务退出后再启动另一组。
   默认窗口为 128K，单槽，内存提示缓存，只监听本机。
   两个并发任务可用 .\start-spellbreak.cmd --slots 2（每槽 64K）。
   四个任务可用 --slots 4（每槽 32K）。槽数共享一份模型，不能再开第二个服务。
   rc.6 在多槽下优化了批量验证和长历史回访。并发调度和舍入可能改变回答。可用
   .\start-spellbreak.cmd --slots 2 --dense-kv 切回之前的计算方式。两种方式的磁盘缓存分开存放。
   如另有 Coder393 Suite 离线包，把两个目录解压到同一个空目录，下载模型后可双击 Suite 下的 start.cmd。
   在另一个终端进入解压目录，运行 .\smoke-test.cmd，预期答案为 96。
   客户端的 OpenAI 兼容基址为 http://127.0.0.1:8093/v1
   两个启动脚本都支持 --check 检查运行文件和模型头，--dry-run 仅预览启动命令。
   物理内存紧张时可以用 --cache-ram 512 减少提示缓存，旧会话可能需要重算。
   多槽内存缓存紧张时会尝试无损压缩检查点。单槽和磁盘缓存保留原来的存储方式。
   也可用 --context 32768 缩小总窗口。
   可用物理内存低于 256 MiB 时推理服务会停止。

3. 温度
   配套主模型的默认温度为 1.0。客户端传入的 temperature 参数优先。
   复现基准或使用原文复用与中文候选校准时，在推理请求里设 temperature = 0。

Windows quick start
   Extract the complete ZIP to a writable NTFS folder. Read the model terms linked above.
   Original model: run download-models.cmd, then start.cmd.
   Merged Spellbreak model: run download-spellbreak.cmd, then start-spellbreak.cmd.
   The presets share draft.gguf. Stop the running server with Ctrl+C before switching.
   Use --slots 2 or --slots 4 for parallel requests. Scheduling and rounding may change
   answers. Add --dense-kv to select the earlier KV calculation path.
   With multiple slots, rc.6 can compress checkpoints when the RAM prompt cache fills.
   Use --cache-ram 512 to retain fewer idle prompts without shrinking the context.
   Run smoke-test.cmd in a second terminal to check the active server.
   This package includes the inference runtime and embedded Python. The paired model
   weights, Intel Vulkan driver and Visual C++ v14 x64 Redistributable are separate.

Project and licenses
   Project source and documentation
   https://github.com/Xtopia5616/coder393-engine-arc-b390
   See LICENSE and NOTICE.md for the project's license and attribution.
   See licenses/third-party for runtime dependencies and python/LICENSE.txt for
   the official embedded Python distribution and its additional terms.
   https://www.python.org/downloads/release/python-31411/

预填充测速
   服务就绪后双击 prefill-test.cmd。脚本连续三次读入同一份 9,507 词元的长文。
   每次关闭提示缓存，median_input_tps 表示三次输入速度的中位数。测速期间请暂停其他请求。
   在终端中运行 .\prefill-test.cmd --runs 1 可只测一次。测速只连接本机服务。

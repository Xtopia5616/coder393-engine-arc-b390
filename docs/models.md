# 配套模型与校验

[返回首页](../README.md) · [校验和下载脚本](../scripts/models.py)

**[B390 推理引擎](../engine/README.md)按下表两份 GGUF 配套调优。** Xtopia（本项目）的 FFN Q2_K 草稿模型并行提出候选，nerkyor 的 Coder393 Q3_LynnStyle 主模型负责验证。默认启动器会同时加载这两份文件。换用其他权重时，兼容性和性能需另行验证。

两份模型卡均标注 Apache-2.0。请一并阅读 [Coder393 模型卡第 7 节](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink/blob/3e1508a670e83a619ee9b7d932455bfc4b752ede/README.md)、[Meta Muse 使用政策](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md)和[草稿来源说明](https://huggingface.co/Xtopia/Muse-Glimmer-1.5-30B-Coder393-EfficientThink-Spellbreak-GGUF/blob/3b50624f52d505d380af200c23b3b8419ad6ce19/NOTICE)。项目的源码许可不替代权重条款。

| 文件位置 | 固定版本与文件 | 字节数 |
|---|---|---:|
| `models/target.gguf` | [nerkyor / Muse-Glimmer-1.5-30B-Coder393-EfficientThink-Q3_LynnStyle.gguf](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink/blob/3e1508a670e83a619ee9b7d932455bfc4b752ede/GGUF/Muse-Glimmer-1.5-30B-Coder393-EfficientThink-Q3_LynnStyle.gguf) | 13,813,944,800 |
| `models/draft.gguf` | [Xtopia / dflash-Muse-Glimmer-1.5-30B-Coder393-Assistant-FFN_Q2_K.gguf](https://huggingface.co/Xtopia/Muse-Glimmer-1.5-30B-Coder393-EfficientThink-Spellbreak-GGUF/blob/3b50624f52d505d380af200c23b3b8419ad6ce19/dflash-Muse-Glimmer-1.5-30B-Coder393-Assistant-FFN_Q2_K.gguf) | 1,096,904,832 |

从 Xtopia 的仓库仅取 **Assistant-FFN_Q2_K** 文件。该仓库还提供其他变体，请使用表中固定版本的链接或[自动下载](#从-hugging-face-下载)。

### SHA-256

```text
1425c4a8e8d669d87ec4451d8b06bb1598520755a55861068d934ad4b7b5941b  target.gguf
d826beb783958cef557b9f3600337244d072caa9d6557ed545d2f8351a4704c2  draft.gguf
```

## 使用已有文件

使用 [Windows 免编译包](windows.md)时，将下面的 `python` 换成 `.\python\python.exe`。从源码运行时，在仓库根目录中执行。替换两个示例路径即可。验证脚本默认只在本地读文件。启动器的 `--check` 核对服务程序、八个 DLL 和 GGUF 文件头，完整散列由第一条 Python 命令计算。

```powershell
$target = '.\models\target.gguf'
$draft = '.\models\draft.gguf'
python -X utf8 -B scripts/models.py --model $target --draft $draft
.\start.cmd --model $target --draft $draft --check
.\start.cmd --model $target --draft $draft
```

## 从 Hugging Face 下载

免编译包用户双击 `download-models.cmd` 即可。使用源码时执行下面的命令。

```powershell
python -X utf8 -B scripts/models.py --download
```

脚本逐个下载缺失的文件。临时文件与目标文件在同一目录，通过长度和 SHA-256 验证后以硬链接方式就位。推荐使用 NTFS。遇到不同版本的已有文件时会报错并保留原文件。连接中断后需重新下载未完成的单个文件。也可以通过上表手动下载，按默认文件名放置后运行不带参数的校验脚本。

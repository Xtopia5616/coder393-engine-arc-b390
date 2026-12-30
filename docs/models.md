# 配套模型与校验

[返回首页](../README.md) · [校验和下载脚本](../scripts/models.py)

**选一个主模型，再配一份 DFlash2 FFN Q2_K 草稿。** [B390 引擎](../engine/README.md)默认加载 nerkyor 的 Coder393 Q3_LynnStyle 原版。v1.0.2 起可用 `--spellbreak` 选择 Xtopia 的 Spellbreak Q3_LynnStyle 合并版。两版共用同一份草稿，每次只加载一个主模型。

Spellbreak 已按 0.5 的强度合并 LoRA，无需另行加载适配器。两份主模型的文件大小相同，但注意力权重不同。请按下表分别存放，用 SHA-256 区分版本。

两份模型卡均标注 Apache-2.0。请一并阅读 [Coder393 模型卡第 7 节](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink/blob/3e1508a670e83a619ee9b7d932455bfc4b752ede/README.md)、[Meta Muse 使用政策](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md)和[草稿来源说明](https://huggingface.co/Xtopia/Muse-Glimmer-1.5-30B-Coder393-EfficientThink-Spellbreak-GGUF/blob/3b50624f52d505d380af200c23b3b8419ad6ce19/NOTICE)。项目的源码许可不替代权重条款。

| 文件位置 | 固定版本与文件 | 字节数 |
|---|---|---:|
| `models/target.gguf` | [nerkyor / Muse-Glimmer-1.5-30B-Coder393-EfficientThink-Q3_LynnStyle.gguf](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink/blob/3e1508a670e83a619ee9b7d932455bfc4b752ede/GGUF/Muse-Glimmer-1.5-30B-Coder393-EfficientThink-Q3_LynnStyle.gguf) | 13,813,944,800 |
| `models/spellbreak.gguf` | [Xtopia / Muse-Glimmer-1.5-30B-Coder393-EfficientThink-Spellbreak-Q3_LynnStyle.gguf](https://huggingface.co/Xtopia/Muse-Glimmer-1.5-30B-Coder393-EfficientThink-Spellbreak-GGUF/blob/3b50624f52d505d380af200c23b3b8419ad6ce19/Muse-Glimmer-1.5-30B-Coder393-EfficientThink-Spellbreak-Q3_LynnStyle.gguf) | 13,813,944,800 |
| `models/draft.gguf` | [Xtopia / dflash-Muse-Glimmer-1.5-30B-Coder393-Assistant-FFN_Q2_K.gguf](https://huggingface.co/Xtopia/Muse-Glimmer-1.5-30B-Coder393-EfficientThink-Spellbreak-GGUF/blob/3b50624f52d505d380af200c23b3b8419ad6ce19/dflash-Muse-Glimmer-1.5-30B-Coder393-Assistant-FFN_Q2_K.gguf) | 1,096,904,832 |

Xtopia 的仓库还有其他草稿变体。请选表中的 **Assistant-FFN_Q2_K** 或使用[自动下载](#从-hugging-face-下载)。

### SHA-256

```text
1425c4a8e8d669d87ec4451d8b06bb1598520755a55861068d934ad4b7b5941b  target.gguf
7cf54af65ddd287470af3c6f319779345a60074b2ae83c499b033017fedea2e9  spellbreak.gguf
d826beb783958cef557b9f3600337244d072caa9d6557ed545d2f8351a4704c2  draft.gguf
```

## 使用已有文件

在仓库根目录或 [Windows 免编译包](windows.md)解压目录执行。免编译包用户将下面的 `python` 换成 `.\python\python.exe`。校验脚本默认只读本地文件，核对大小及完整 SHA-256。启动器的 `--check` 检查服务程序、八个 DLL 和 GGUF 文件头，使用合并版时还会核对主模型大小和名称标记。

使用默认路径时，按选定主模型执行其中一条命令。

```powershell
python -X utf8 -B scripts/models.py
python -X utf8 -B scripts/models.py --spellbreak
```

也可直接指定已有文件的路径。下面以合并版为例。指定合并版的路径时仍需加 `--spellbreak`，以便启用对应的[单行补全规则](usage.md#单行补全)。使用原版时将 `$target` 指向原版文件并去掉三条命令中的 `--spellbreak`。

```powershell
$target = 'D:\GGUF\spellbreak.gguf'
$draft = 'D:\GGUF\draft.gguf'
python -X utf8 -B scripts/models.py --spellbreak --model $target --draft $draft
.\start.cmd --spellbreak --model $target --draft $draft --check
.\start.cmd --spellbreak --model $target --draft $draft
```

## 从 Hugging Face 下载

| 主模型 | 免编译包中双击 | 从源码目录执行 |
|---|---|---|
| 原版（默认） | `download-models.cmd` | `python -X utf8 -B scripts/models.py --download` |
| Spellbreak | `download-spellbreak.cmd` | `python -X utf8 -B scripts/models.py --spellbreak --download` |

每条命令只下载所选主模型和共用草稿中缺少的文件。临时文件与目标文件在同一目录，通过长度和 SHA-256 验证后以硬链接方式就位。推荐使用 NTFS。遇到不同版本的已有文件时会报错并保留原文件。连接中断后需重新下载未完成的单个文件。

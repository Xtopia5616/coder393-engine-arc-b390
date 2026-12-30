# Source and licensing

**coder393-on-intel-arc-b390** is an independent project. No affiliation with Intel, the model publishers or the llama.cpp maintainers is implied.

| Component | Origin and scope |
|---|---|
| Original launcher, tests, new engine code, project modifications and documentation | Copyright © 2026 Xtopia5616 and contributors. [MIT + No Capture 1.1](LICENSE), SPDX `LicenseRef-MITNC-1.1`. Source-available. [License template](https://github.com/the-shop/mitnc/blob/v1.1/LICENSE). |
| llama.cpp and ggml, including any upstream lines in the patch and adapted code | Copyright © 2023–2026 The ggml authors. The original material retains its [MIT terms](licenses/llama.cpp.txt). [Upstream revision](https://github.com/ggml-org/llama.cpp/tree/1d113fe07aaf9ab8cd2348b386df10c6df711374). |
| Main GGUF | [nerkyor, Muse Glimmer 1.5 30B Coder393 EfficientThink](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink). The publisher's model card lists Apache-2.0. |
| Optional merged target GGUF | [Xtopia, Coder393 EfficientThink Spellbreak Q3_LynnStyle](https://huggingface.co/Xtopia/Muse-Glimmer-1.5-30B-Coder393-EfficientThink-Spellbreak-GGUF), based on the nerkyor model with the [Spellbreak adapter](https://huggingface.co/spellbreak/Muse-Glimmer-1.5-30B-uncensored-GGUF) merged at 0.5. See the upstream model cards for terms and attribution. |
| DFlash2 assistant GGUF | [Xtopia, FFN Q2_K variant](https://huggingface.co/Xtopia/Muse-Glimmer-1.5-30B-Coder393-EfficientThink-Spellbreak-GGUF). The publisher's model card lists Apache-2.0. |

The root license applies only to original work the contributors can license. It does not replace licenses for upstream material or independently distributed dependencies. The source checkout excludes model weights and compiled runtimes. Model weights are downloaded separately. Each preset uses one target GGUF and one shared draft GGUF.

The Windows x64 release ZIP includes the compiled Vulkan runtime and the [official CPython 3.14.11 embeddable distribution](https://www.python.org/downloads/release/python-31411/). Its Python files are unmodified. See `python/LICENSE.txt` for the Python license and the terms for the components included there, including Microsoft Distributable Code. The runtime's additional notices are in `licenses/third-party/`. These components retain their respective licenses. The Intel driver and Microsoft Visual C++ v14 x64 Redistributable installer are not included.

See [credits and measurements](https://github.com/Xtopia5616/coder393-on-intel-arc-b390/blob/main/docs/credits.md) for the upstream model, quantization, research and runtime contributions. Please also review the [Meta Muse Usage Policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md) referenced by the model publisher. See [build details](https://github.com/Xtopia5616/coder393-on-intel-arc-b390/blob/main/engine/README.md) and [model revisions and checksums](https://github.com/Xtopia5616/coder393-on-intel-arc-b390/blob/main/docs/models.md).

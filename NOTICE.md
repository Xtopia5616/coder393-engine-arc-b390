# Source and licensing

**coder393-on-intel-arc-b390** is an independent project. No affiliation with Intel, the model publishers or the llama.cpp maintainers is implied.

| Component | Origin and scope |
|---|---|
| Original launcher, tests, new engine code, project modifications and documentation | Copyright © 2026 Xtopia5616 and contributors. [MIT + No Capture 1.1](LICENSE), SPDX `LicenseRef-MITNC-1.1`. Source-available. [License template](https://github.com/the-shop/mitnc/blob/v1.1/LICENSE). |
| llama.cpp and ggml, including any upstream lines in the patch and adapted code | Copyright © 2023–2026 The ggml authors. The original material retains its [MIT terms](licenses/llama.cpp.txt). [Upstream revision](https://github.com/ggml-org/llama.cpp/tree/1d113fe07aaf9ab8cd2348b386df10c6df711374). |
| Main GGUF | [nerkyor, Muse Glimmer 1.5 30B Coder393 EfficientThink](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink). The publisher's model card lists Apache-2.0. |
| DFlash2 assistant GGUF | [Xtopia, FFN Q2_K variant](https://huggingface.co/Xtopia/Muse-Glimmer-1.5-30B-Coder393-EfficientThink-Spellbreak-GGUF). The publisher's model card lists Apache-2.0. |

The root license applies only to original work the contributors can license. It does not replace licenses for existing upstream material or independently distributed dependencies. The two GGUF files, the upstream source tree, build toolchain, Shaderc dependencies and compiled runtime are obtained or built separately. When redistributing a build, check the licenses and notices for the components actually included.

See [credits and measurements](docs/credits.md) for the upstream model, quantization, research and runtime contributions. Please also review the [Meta Muse Usage Policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md) referenced by the model publisher. For integration boundaries, see [engine/README.md](engine/README.md). For model revisions and checksums, see [docs/models.md](docs/models.md).

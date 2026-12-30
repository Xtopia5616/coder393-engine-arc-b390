# coder393-on-intel-arc-b390

[中文首页](../README.md) · [Attribution](credits.md) · [Benchmark](benchmark.md) · [Model files](models.md) · [Build](../engine/README.md) · [Licensing](../NOTICE.md)

This Windows inference engine pairs **Muse Glimmer 1.5 30B Coder393** with a DFlash2 draft model. Its Vulkan kernels and speculative decoding are tuned for **Intel Arc B390**.

**Paired models on Hugging Face** · [Q3_LynnStyle target](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink/blob/3e1508a670e83a619ee9b7d932455bfc4b752ede/GGUF/Muse-Glimmer-1.5-30B-Coder393-EfficientThink-Q3_LynnStyle.gguf) + [FFN Q2_K draft](https://huggingface.co/Xtopia/Muse-Glimmer-1.5-30B-Coder393-EfficientThink-Spellbreak-GGUF/blob/3b50624f52d505d380af200c23b3b8419ad6ce19/dflash-Muse-Glimmer-1.5-30B-Coder393-Assistant-FFN_Q2_K.gguf) · [Download and verify](models.md)

## Performance on Intel Arc B390

On two refactoring tasks, upstream DFlash2 with a draft cap of 15 cut combined wait time from **59.36 s to 17.11 s**. The B390 engine reduced it by another **39% to 10.43 s**. All four configurations returned byte-identical code.

| Task | Official, no draft | Official, cap 3 | Official, cap 15 | B390 v1.0.1 |
|---|---:|---:|---:|---:|
| Python and C++ refactoring | 7.19 tps | 15.83 tps | 28.67 tps | **46.32 tps** |
| Chinese editing | 7.23 tps | 15.99 tps | 29.90 tps | **52.98 tps** |
| Chinese prose | 7.27 tps | 5.54 tps | 2.97 tps | **8.57 tps** |
| Two short Chinese answers, total | 3.93 s | 2.95 s | 3.85 s | **1.84 s** |
| Four long-document lookups via chat, total | 56.79 s | 46.55 s | 65.57 s | **25.23 s** |

One pass on the same machine at 32K and temperature 0. Official configurations passed one of two edits. This engine passed both with a shorter response. Prose was timed only. [Results and test conditions](benchmark.md) · [Per-request data](../benchmarks/b390-32k/v1.0.1/README.md)

## Contributors

Meta Superintelligence Labs developed Muse Glimmer. nerkyor provided Coder393 post-training and the mixed-precision target GGUF. The DFlash researchers and Inco AI developed the draft methods. The llama.cpp and ggml communities implemented Vulkan inference, DFlash2, caching and serving.

Xtopia (this project) requantized the draft model's feed-forward weights, shrinking the file by 33.35%. All three draft configurations use this file. The B390 engine also tunes matrix and attention kernels, adjusts draft length, calibrates Chinese candidates and reuses unchanged text or code. [Contributors and measurements](credits.md)

## Build and run

Install Git, Python 3.10+, PowerShell 7.2+, Visual Studio with Desktop development with C++, CMake 3.22.1+, Ninja and the x64 Vulkan SDK. Prefer a short checkout path. The build downloads [llama.cpp b13681](https://github.com/ggml-org/llama.cpp/tree/1d113fe07aaf9ab8cd2348b386df10c6df711374) and shader dependencies. Model files require about 14.9 GB of disk space in addition to build storage.

```powershell
git clone https://github.com/Xtopia5616/coder393-on-intel-arc-b390.git
cd coder393-on-intel-arc-b390
.\start.cmd --dry-run
pwsh -NoProfile -File .\engine\build.ps1 -Jobs 4
```

Use both GGUF files linked above with this engine. Other weights may not activate the same optimizations. Review the [model sources and terms](models.md) before downloading. The downloader verifies the size and SHA-256 of each file.

```powershell
python -X utf8 -B scripts/models.py --download
.\start.cmd --check
.\start.cmd
```

To reuse existing weights, pass `--model PATH --draft PATH` to the launcher and to the model checker. In a second shell, run `python -X utf8 -B scripts/smoke.py` in the project directory.

The local OpenAI-compatible endpoint is `http://127.0.0.1:8093/v1`. Defaults are a 131,072-token window, one slot, Q4_0 KV, six checkpoints and 1,024 MiB of in-memory prompt cache. Use `--context 32768` to reduce the window. Disk caching is opt-in via `--disk-cache DIR` and can retain recoverable prompt content. Press Ctrl+C to stop. The launcher stops inference below 256 MiB of available physical RAM. A Windows low-memory notification increases polling frequency and triggers a warning.

## Verification and licensing

See [validation](validation.md) for the native and Python test commands. All 29 local service regression checks matched the historical daily configuration on the test machine. Historical speed comparisons are workload-specific. No precompiled runtime or weights are included.

Original work is source-available under [MIT + No Capture 1.1](../LICENSE). Upstream llama.cpp and ggml material retains its [MIT license](../licenses/llama.cpp.txt). See [NOTICE](../NOTICE.md) for the scope.

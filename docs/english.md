# coder393-on-intel-arc-b390

[中文首页](../README.md) · [Attribution](credits.md) · [Benchmark](benchmark.md) · [Model files](models.md) · [Build](../engine/README.md) · [Licensing](../NOTICE.md)

Run Muse Glimmer 1.5 30B Coder393 locally on Intel Arc B390 under Windows x64. The biggest measured gains were in localized edits that preserve much of the source. Version 1.0.1 retains the V5.5 configuration and fixes unwanted chat turns in single-line raw completions. [Rebuild the server when upgrading](../engine/README.md#从旧版本升级).

## What the upstream projects contribute

Meta Superintelligence Labs developed Muse Glimmer. nerkyor provided Coder393 post-training and the mixed-precision GGUF. The DFlash researchers and Inco AI developed the draft methods. The llama.cpp and ggml communities implemented Vulkan inference, DFlash2, caching and serving. All draft runs use Xtopia's FFN Q2_K assistant, 33.35% smaller on disk than the Q4_K_M source. [Contributor records and measurements](credits.md) distinguish these contributions from the B390 changes.

This project tunes Vulkan matrix and attention kernels, varies draft length, calibrates later Chinese candidates and reuses unchanged text or code. On two small refactors the upstream runtime already cut combined wait time from **59.36 s to 17.11 s** using DFlash2 with a cap of 15. This project brought it down to **10.43 s** with byte-identical output.

| One pass at 32K, raw completion | Official, no draft | Official, cap 3 | Official, cap 15 | B390 v1.0.1 |
|---|---:|---:|---:|---:|
| Python and C++ refactoring, tokens/s | 7.19 | 15.83 | 28.67 | 46.32 |
| Chinese editing, tokens/s | 7.23 | 15.99 | 29.90 | 52.98 |
| Chinese prose, tokens/s | 7.27 | 5.54 | 2.97 | 8.57 |
| Strict checks passed | 9/10 | 9/10 | 9/10 | 10/10 |

The official results are from the original run. The project column is the v1.0.1 retest on the same machine. Official builds passed one of two edits, v1.0.1 passed both with a shorter response. Prose differed and was not graded. All four lookups in one document returned extra text on v1.0.0. On v1.0.1 the raw and chat endpoints each passed all four. See [per-request data](../benchmarks/b390-32k/v1.0.1/README.md) and the [original run](../benchmarks/b390-32k/README.md). The [reproduction guide](benchmark.md#自己复测) includes the official binary and invocation.

## Build and run

Install Git, Python 3.10+, PowerShell 7.2+, Visual Studio with Desktop development with C++, CMake 3.22.1+, Ninja and the x64 Vulkan SDK. Prefer a short checkout path. The build downloads [llama.cpp b13681](https://github.com/ggml-org/llama.cpp/tree/1d113fe07aaf9ab8cd2348b386df10c6df711374) and shader dependencies. Model files require about 14.9 GB of disk space in addition to build storage.

```powershell
git clone https://github.com/Xtopia5616/coder393-on-intel-arc-b390.git
cd coder393-on-intel-arc-b390
.\start.cmd --dry-run
pwsh -NoProfile -File .\engine\build.ps1 -Jobs 4
```

Review the [model sources and terms](models.md) before fetching weights. The optional downloader verifies the size and SHA-256 of each file. On NTFS it links each verified file into place without replacing existing files.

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

# coder393-on-intel-arc-b390

[Windows x64 ZIP](https://github.com/Xtopia5616/coder393-on-intel-arc-b390/releases/download/v1.0.1/coder393-on-intel-arc-b390-v1.0.1-windows-x64.zip) · [Quick start](#windows-x64-release-recommended) · [中文首页](../README.md) · [Attribution](credits.md) · [Benchmark](benchmark.md) · [Model files](models.md) · [Build](../engine/README.md) · [Licensing](../NOTICE.md)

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

## How the engine evolved

Each row is a separate comparison on the B390. The gains are workload-specific and cannot be added together.

| Experiment | Change | Result |
|---|---|---|
| V2 → V3 | Adjust draft length from recent results | Four long-document lookups, 64.35 → 29.06 s total |
| V3.2 → V3.4 | Move drafting to the GPU and tune quantization, vocabulary and kernels | C++ LRU cache, 11.78 → about 26.6 tps |
| V4.6j → V4.7r | Fuse parts of attention and decoding | 128K prefill, 291.20 → 251.11 s |
| V5.0 → V5.1 | Reorder KV workgroups | 127,178-token prefill, 235.53 → 222.43 s |
| V5.1 → V5.2 | Expand the Chinese draft vocabulary and batch short follow-ups | Ten follow-ups, 29.43 → 25.95 s total |
| V5.3 off → auto | Reuse matching code and back off when it stops helping | Three refactors, 41.99 → 45.47 tps |
| V5.3 → V5.4 | Reuse unchanged Chinese passages | Three edits, 40.97 → 51.65 tps, 55 → 40 verification rounds |
| V5.4 → V5.5 | Calibrate later draft positions and recognize explicit replacements | Nine edits, 42.46 → 44.81 tps, 76.25% → 78.02% acceptance |

The public v1.0.1 release uses V5.5. V5.6 experimented with a learned first-position selector. It saved about 17 ms per passage on eight fresh Chinese continuations at 128K. [Experiment history](history.md) · [Selection criteria](validation.md#选型依据)

## Windows x64 release (recommended)

1. Download the **[v1.0.1 Windows x64 ZIP, 28 MB](https://github.com/Xtopia5616/coder393-on-intel-arc-b390/releases/download/v1.0.1/coder393-on-intel-arc-b390-v1.0.1-windows-x64.zip)** and [SHA-256 checksum](https://github.com/Xtopia5616/coder393-on-intel-arc-b390/releases/download/v1.0.1/coder393-on-intel-arc-b390-v1.0.1-windows-x64.zip.sha256). Extract the whole ZIP to a writable NTFS folder. The package includes the engine and embedded Python. You need an Intel driver with Vulkan support and the [Microsoft Visual C++ v14 x64 runtime](https://aka.ms/vc14/vc_redist.x64.exe).
2. Review the [model terms](models.md), then run `download-models.cmd` to download and verify the paired weights (about 14.9 GB). If you already have both files, skip the download and pass `--model PATH --draft PATH` to `start.cmd` in step 3.
3. Run `start.cmd` once. When the server is ready, run `.\smoke-test.cmd` in a second terminal in the same folder. Expect `96` and a `stop` finish reason.

## Build from source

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

## Client settings

The paired target defaults to **temperature 1.0** when the client omits the setting. We set `temperature = 0` in benchmarks to reduce sampling variance. Greedy requests can also use the B390 text reuse and Chinese candidate calibration paths. Regular DFlash2 can still run at positive temperatures.

The local OpenAI-compatible endpoint is `http://127.0.0.1:8093/v1`. Defaults are a 131,072-token window, one slot, Q4_0 KV, six checkpoints and 1,024 MiB of in-memory prompt cache. Use `--context 32768` to reduce the window. Disk caching is opt-in via `--disk-cache DIR` and can retain recoverable prompt content. Press Ctrl+C to stop. The launcher stops inference below 256 MiB of available physical RAM. A Windows low-memory notification increases polling frequency and triggers a warning.

## Verification and licensing

See [validation](validation.md) for the native and Python test commands. All 29 local service regression checks matched the historical daily configuration on the test machine. Historical speed comparisons are workload-specific. Model weights are downloaded separately.

Original work is source-available under [MIT + No Capture 1.1](../LICENSE). Upstream llama.cpp and ggml material retains its [MIT license](../licenses/llama.cpp.txt). See [NOTICE](../NOTICE.md) for the scope.

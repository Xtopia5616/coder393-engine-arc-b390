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

A draft cap that sped up arithmetic functions slowed down interval merging. That prompted cost-based scheduling. Later work focused on memory traffic and reducing verification rounds when editing existing text.

Follow each version link for detailed records in Chinese. Prefill measures prompt processing. Each row has its own comparison and the gains cannot be added together. [History and current settings](history.md)

[Early builds to V3](#from-fixed-drafts-to-gpu-inference) · [V4 kernels](#vulkan-kernels-and-long-prompts) · [V5 prompts and edits](#long-prefixes-code-and-chinese-editing) · [Skip to installation](#windows-x64-release-recommended)

### From fixed drafts to GPU inference

| Stage | Change | Observed result |
|---|---|---|
| [Fixed cap 15](history-v2-v35.md#早期固定草稿) | Vulkan target with CPU drafts | Arithmetic functions 7.16 → 19.84 tps, interval merge 6.57 → 4.15 tps |
| [G128 prototype](history-v2-v35.md#g128-自适应原型) | Run draft projections on the NPU and switch between 15, 8 and 4 by acceptance | Interval merge 6.57 tps on auto vs 8.48 tps at cap 4 |
| [V2 policy](history-v2-v35.md#v2-退避与-cpu-草稿) | Start CPU drafting at 15 and back off after misses | Arithmetic functions, three runs, fixed cap 15 vs adaptive 18.96 → 23.53 tps |
| [V2 cache](history-v2-v35.md#64k-主模型-kv-量化) | Change target KV from Q8_0 to Q4_0 | 65,060-token lookup, KV footprint 488.62 → 258.68 MiB |
| [V2 sliding window](history-v2-v35.md#128k-磁盘缓存与草稿滑窗) | Build only the required tail of draft state while the target still reads the full prompt | 129,356-token cold prefill 593.24 → 537.56 s |
| [V3](history-v2-v35.md#v3-按验证成本选择草稿长度) | Choose draft length by cost and split small follow-up batches | Four lookups after cache restore, V2 policy vs auto in one build, 64.35 → 29.06 s |
| [V3.1](history-v2-v35.md#v31-允许一次短暂失速) | Retry a short-lived slowdown before reducing the draft cap | JSON sorting 11 → 7 rounds, 6.51 → 6.19 s, four warm code tasks slower |
| [V3.2](history-v2-v35.md#v32-合并无缓存预填充) | Batch uncached prompts more densely | 8K prefill 26.18 → 24.36 s, saving 1.30 s including generation |
| [V3.2 Vulkan](history-v2-v35.md#v32-vulkan-前馈层内核) | Retune FFN weight unpacking and reads | 8K prefill 24.86 → 24.35 s, within run variability |
| [V3.2 Pair](history-v2-v35.md#v32-pair-双行权重重排) | Interleave adjacent rows for prefill and decode | 8K prefill plus generation with drafts 31.31 → 31.38 s |
| [V3.3](history-v2-v35.md#v33-把草稿搬到-gpu) | Move drafting to GPU, split the output head and tune small batches | C++ LRU generation 11.78 → 24.99 tps |
| [V3.4](history-v2-v35.md#v34-让草稿只计算常用词和当前输入的生词) | Use Q2_K draft FFN weights with static and dynamic vocabulary slots | Same LRU task 24.99 → 26.58–26.65 tps |
| [V3.5](history-v2-v35.md#v35-优化长文预填充) | Tune Q3_K and skip unused draft feature work | 8K prefill 23.51 → 20.58 s, LRU 26.50 → 20.97 tps |
| [V3.5.1](history-v2-v35.md#v351-尾批动态词表缓存与融合试验) | Tune partial batches and cache dynamic vocabulary rows | A cache-key bug shortened code from 256 to 98 tokens, so timing was excluded |
| [V3.6](history-v36-v41.md#v36-让-npu-分担前馈层计算) | Offload part of 18 FFN layers to the NPU | 8K prefill cost 1.89 s more on first use and saved 0.49 s on the second |
| [V3.7](history-v36-v41.md#v37-减少-windows-下的-gpu-提交次数) | Raise the GPU submission limit from 100 to 500 nodes | Second GPU-only 8K prefill 20.824 → 20.436 s |
| [V3.8](history-v36-v41.md#v38-选择纯-gpu-并修复重复运行不一致) | Select GPU-only execution and fix a shared-memory race | 32K prefill 89.75 → 85.67 s with about 3 GiB more free memory |
| [V3.9–3.9.6](history-v36-v41.md#v39-逐步把-8k-预填充降到-17-秒以内) | Screen attention, matrix reads, integer projections and microbatches | V3.9.6 at 256 / 512 / 1,024 tokens per batch took 18.094 / 17.682 / 20.261 s for 8K prefill |
| [V3.9.7](history-v36-v41.md#v397-缩小矩阵分块) | Use smaller reduction tiles and halve shared memory per group | Median 8K prefill from three processes against V3.8, 19.850 → 16.442 s |
| [V3.9.8](history-v36-v41.md#v398-合并相邻数据的解包和读取) | Combine adjacent reads and reuse scale data | Median 8K prefill 16.442 → 15.716 s under the same protocol |

### Vulkan kernels and long prompts

| Stage | Change | Observed result |
|---|---|---|
| [V4.0](history-v36-v41.md#v40-让一次权重解包服务更多词元) | Process 512 tokens per matrix tile to reuse unpacked weights | First 8K prefill screen, V3.9 vs new tiling and gating, 534.29 → 557.09 tps |
| [V4.1](history-v36-v41.md#v41-分开选择解码内核和长文注意力) | Separate decode changes from optional FastFA | 127,160-token prefill 396.24 → 370.33 s, top choice changed on 1 of 22 short prefixes |
| [V4.2](history-v42-v47.md#v42) | Fuse the Hadamard transform, scaling and quantization, then vary the draft cap | 8K lookup at cap 6 vs 4, 14.92 → 15.88 tps with different output lengths |
| [V4.3–4.3c](history-v42-v47.md#v43) | Write the required layout directly and prefetch the next tile | 32K prefill on the regular path, V4.2 vs V4.3c, 69.51 → 58.21 s |
| [V4.3d](history-v42-v47.md#v43d按缓存长度切换-fastfa16) | Select FastFA16 by cache length | Against V4.2 FastFA, 128K prefill 388.08 → 322.60 s, generation 14.96 → 9.45 tps |
| [V4.4–4.4d](history-v42-v47.md#v44) | Test skipping work, then use tiled, single-pass attention | V4.3 vs V4.4d, C++ follow-up at 128K 15.91 → 18.08 tps |
| [V4.5a–4.5c](history-v42-v47.md#v45) | Test three alternative target FFN quantizations | 128K prefill 438.4 / 381.3 / 371.3 tps for V4.4d / V4.5a / V4.5b. All three V4.5 variants were retired |
| [V4.6–4.6i](history-v42-v47.md#v46) | Fuse gating and correct Q2_K half-block offsets | The V4.6i fix changed a refactor from fail to pass, 14.07 → 17.31 tps |
| [V4.6j](history-v42-v47.md#v46j排除上一条请求留下的缓存值) | Exclude invalid KV columns from scaling | Repeated output lengths changed from 643 / 431 / 648 to 643 / 643 / 643 with identical text |
| [V4.7 initial](history-v42-v47.md#v47) | Check follow-up cost after tuning prefill | 128K prefill about 293 → 260.48 s, follow-up about 22.26 → 14.19 tps |
| [V4.7r](history-v42-v47.md#v47r七项融合只留两项) | Use 32-column attention tiles and retain two of seven decode fusions | Fresh V4.6j comparison, 128K prefill 291.20 → 251.11 s, follow-up 17.06 → 17.61 tps |
| [V4.8](history-v48-v51.md#v48) | Stagger matrix reads and revise value-vector loads | Against V4.7r, 32K prefill 46.96 → 45.12 s, a separate refactor 19.27 → 16.64 tps |
| [V4.9](history-v48-v51.md#v49) | Use integer dot products with Q4_0 keys | 128K follow-up 22.00 tps vs 19.33 and 19.20 in surrounding runs, no prefill gain |

### Long prefixes, code and Chinese editing

| Stage | Change | Observed result |
|---|---|---|
| [V5.0](history-v48-v51.md#v50) | Split prefix and masked tail, fuse normalization and packing | 128K prefill from V4.9 mean 244.44 → 235.28 s, follow-up about 20 → 17.24 tps |
| [V5.1](history-v48-v51.md#v51) | Group queries by KV head to reduce shared memory | 127,178-token prefill 235.53 → 222.43 s, follow-up generation 10.76 → 9.88 s |
| [V5.2 Chinese](history-v52-v56.md#v52) | Expand draft vocabulary and batch up to 24 new tokens | Ten follow-ups vs V5.1, 29.43 → 25.95 s, all answers correct |
| [V5.2 code](history-v52-v56.md#代码复用先做成独立入口) | Verify up to 15 tokens from unambiguous source matches | After the counting fix, regular vs code preset, 42.53 → 49.40 tps over three refactors, 86 → 70 rounds |
| [V5.3](history-v52-v56.md#v53) | Automatically suspend and retry code reuse based on cost | Same build with reuse off vs auto, three refactors 41.99 → 45.47 tps |
| [V5.4](history-v52-v56.md#v54) | Reuse unchanged Chinese passages and recent word choices | Three edits 40.97 → 51.65 tps, 55 → 40 verification rounds |
| [V5.5](history-v52-v56.md#v55) | Calibrate later draft positions and recognize explicit replacements | Nine edits 42.46 → 44.81 tps, acceptance 76.25% → 78.02% |
| [V5.6 trial](history-v52-v56.md#v56) | Train a first-position selector over 16 candidates | Eight fresh continuations at a 128K window, 9.26 → 9.28 tps, about 17 ms saved per passage. Not adopted |

**Public release v1.0.1 uses V5.5.** [Selection criteria](validation.md#选型依据) · [Current settings](../launcher/profile.json) · [Public benchmark](benchmark.md)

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

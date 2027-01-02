# coder393-engine-arc-b390

[Stable ZIP](https://github.com/Xtopia5616/coder393-engine-arc-b390/releases/download/v1.0.2/coder393-on-intel-arc-b390-v1.0.2-windows-x64.zip) · [Multi-slot preview](https://github.com/Xtopia5616/coder393-engine-arc-b390/releases/tag/v1.1.0-rc.6) · [Quick start](#windows-x64-release-recommended) · [中文首页](../README.md) · [Attribution](credits.md) · [Benchmark](benchmark.md) · [Model files](models.md) · [Build](../engine/README.md) · [Licensing](../NOTICE.md)

This Windows inference engine pairs **Muse Glimmer 1.5 30B Coder393** with a DFlash2 draft model. Its Vulkan kernels and speculative decoding are tuned for **Intel Arc B390**.

Choose either the [original Q3_LynnStyle target](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink/blob/3e1508a670e83a619ee9b7d932455bfc4b752ede/GGUF/Muse-Glimmer-1.5-30B-Coder393-EfficientThink-Q3_LynnStyle.gguf) (default) or the [Spellbreak merge](https://huggingface.co/Xtopia/Muse-Glimmer-1.5-30B-Coder393-EfficientThink-Spellbreak-GGUF/blob/3b50624f52d505d380af200c23b3b8419ad6ce19/Muse-Glimmer-1.5-30B-Coder393-EfficientThink-Spellbreak-Q3_LynnStyle.gguf). Both use the same [FFN Q2_K draft](https://huggingface.co/Xtopia/Muse-Glimmer-1.5-30B-Coder393-EfficientThink-Spellbreak-GGUF/blob/3b50624f52d505d380af200c23b3b8419ad6ce19/dflash-Muse-Glimmer-1.5-30B-Coder393-Assistant-FFN_Q2_K.gguf). Xtopia merged the Spellbreak LoRA at scale 0.5, so no separate adapter is needed.

## Performance on Intel Arc B390

On two refactoring tasks, upstream DFlash2 with a draft cap of 15 cut combined wait time from **59.36 s to 17.11 s**. The B390 engine reduced it by another **39% to 10.43 s**. All four configurations returned byte-identical code.

| Task | Official, no draft | Official, cap 3 | Official, cap 15 | This project |
|---|---:|---:|---:|---:|
| Uncached prefill, 9,507 tokens | 342.51 input tps | 345.58 input tps | 340.74 input tps | **741.81 input tps** |
| Python and C++ refactoring | 7.19 tps | 15.83 tps | 28.67 tps | **46.32 tps** |
| Chinese editing | 7.23 tps | 15.99 tps | 29.90 tps | **52.98 tps** |
| Chinese prose | 7.27 tps | 5.54 tps | 2.97 tps | **8.57 tps** |
| Two short Chinese answers, total | 3.93 s | 2.95 s | 3.85 s | **1.84 s** |
| Four long-document lookups via chat, total | 56.79 s | 46.55 s | 65.57 s | **25.23 s** |

Uncached prefill took 12.82 s, compared with 27.51 s for the fastest upstream configuration. Run `prefill-test.cmd` with a local server ready to [repeat the test](benchmark.md#prefill). All four configurations used the original target on the same machine for one pass at 32K and temperature 0. Official configurations passed one of two edits. This engine passed both with a shorter response. Prose was timed only. [Results and test conditions](benchmark.md) · [Per-request data](../benchmarks/b390-32k/v1.0.1/README.md)

## Contributors

Meta Superintelligence Labs developed Muse Glimmer. nerkyor provided Coder393 post-training and the mixed-precision target GGUF. The DFlash researchers and Inco AI developed the draft methods. The llama.cpp and ggml communities implemented Vulkan inference, DFlash2, caching and serving.

Xtopia (this project) requantized the draft model's feed-forward weights, shrinking the file by 33.35%. All three draft configurations use this file. The B390 engine also tunes matrix and attention kernels, adjusts draft length, calibrates Chinese candidates and reuses unchanged text or code. [Contributors and measurements](credits.md)

## Windows x64 release (recommended)

1. Choose the single-slot **[v1.0.2 Windows x64 ZIP](https://github.com/Xtopia5616/coder393-engine-arc-b390/releases/download/v1.0.2/coder393-on-intel-arc-b390-v1.0.2-windows-x64.zip)** and [SHA-256 checksum](https://github.com/Xtopia5616/coder393-engine-arc-b390/releases/download/v1.0.2/coder393-on-intel-arc-b390-v1.0.2-windows-x64.zip.sha256), or get the [rc.6 ZIP](https://github.com/Xtopia5616/coder393-engine-arc-b390/releases/download/v1.1.0-rc.6/coder393-engine-arc-b390-v1.1.0-rc.6-windows-x64.zip) and its [checksum](https://github.com/Xtopia5616/coder393-engine-arc-b390/releases/download/v1.1.0-rc.6/coder393-engine-arc-b390-v1.1.0-rc.6-windows-x64.zip.sha256) for one, two or four slots. Extract the whole ZIP to a writable NTFS folder. The package includes the engine and embedded Python. You need an Intel driver with Vulkan support and the [Microsoft Visual C++ v14 x64 runtime](https://aka.ms/vc14/vc_redist.x64.exe).
2. Review the [model terms and checksums](models.md). Choose one row below and double-click its download script, then its launcher. Each pair needs about 14.9 GB. Both targets together with the shared draft use about 28.7 GB.
3. When the server is ready, run `.\smoke-test.cmd` in a second terminal in the same folder. Expect `96` and a `stop` finish reason. Press Ctrl+C and wait for shutdown before switching models.

| Target | Download and verify | Start |
|---|---|---|
| Original (default) | `download-models.cmd` | `start.cmd` |
| Spellbreak | `download-spellbreak.cmd` | `start-spellbreak.cmd` |

## Build from source

Install Git, Python 3.10+, PowerShell 7.2+, Visual Studio with Desktop development with C++, CMake 3.22.1+, Ninja and the x64 Vulkan SDK. Prefer a short checkout path. The build downloads [llama.cpp b13681](https://github.com/ggml-org/llama.cpp/tree/1d113fe07aaf9ab8cd2348b386df10c6df711374) and shader dependencies. Model files require about 14.9 GB of disk space in addition to build storage.

```powershell
git clone https://github.com/Xtopia5616/coder393-engine-arc-b390.git
cd coder393-engine-arc-b390
.\start.cmd --dry-run
pwsh -NoProfile -File .\engine\build.ps1 -Jobs 4
```

Review the [model sources and terms](models.md) before downloading. The following commands download and verify the original target and draft, check the runtime files and start the server.

```powershell
python -X utf8 -B scripts/models.py --download
.\start.cmd --check
.\start.cmd
```

For Spellbreak, run `python -X utf8 -B scripts/models.py --spellbreak --download` and `.\start.cmd --spellbreak`. Omit `--download` to verify file sizes and SHA-256 locally. To reuse existing files, pass `--model PATH --draft PATH` to both commands. Keep `--spellbreak` when using custom paths for the merged model. In a second shell, run `python -X utf8 -B scripts/smoke.py` in the project directory.

## Client settings

The `--spellbreak` preset overrides `general.name` in memory so the Chinese draft vocabulary optimization recognizes the merged model. The GGUF on disk stays unchanged. Clients see the model ID `Coder393-Spellbreak`.

For [eligible single-line requests](usage.md#单行补全) to the native `/completion` endpoint at temperature 0 with a newline stop, the original preset retains the v1.0.1 rule that suppresses `<|eom|>` throughout generation. Spellbreak sets `CODER_B390_LINE_EOM=1`. It suppresses that token only until the answer has visible content, then treats it as an end signal to avoid continuing into repeated instructions. Chat and OpenAI-compatible endpoints are unaffected.

The paired target defaults to **temperature 1.0** when the client omits the setting. We set `temperature = 0` in benchmarks to reduce sampling variance. Greedy requests can also use the B390 text reuse and Chinese candidate calibration paths. Regular DFlash2 can still run at positive temperatures.

The local OpenAI-compatible endpoint is `http://127.0.0.1:8093/v1`. Defaults are a 131,072-token window, one slot, Q4_0 KV, six checkpoints and 1,024 MiB of in-memory prompt cache. Use `--context 32768` to reduce the window. Disk caching is opt-in via `--disk-cache DIR` and can retain recoverable prompt content. Press Ctrl+C to stop. The launcher stops inference below 256 MiB of available physical RAM. A Windows low-memory notification increases polling frequency and triggers a warning.

## How the engine evolved

A draft cap that sped up arithmetic functions slowed down interval merging. That prompted cost-based scheduling. Later work focused on memory traffic and reducing verification rounds when editing existing text.

Prefill measures prompt processing. Each row compares a separate experiment. The gains cannot be added together. [Experiment history and current settings](history.md)

### From fixed drafts to GPU inference

| Stage | Change | Observed result |
|---|---|---|
| Fixed cap 15 | Vulkan target with CPU drafts | Arithmetic functions 7.16 → 19.84 tps, interval merge 6.57 → 4.15 tps |
| G128 prototype | Run draft projections on the NPU and switch between 15, 8 and 4 by acceptance | Interval merge 6.57 tps on auto vs 8.48 tps at cap 4 |
| v0.2 policy | Start CPU drafting at 15 and back off after misses | Arithmetic functions, three runs, fixed cap 15 vs adaptive 18.96 → 23.53 tps |
| v0.2 cache | Change target KV from Q8_0 to Q4_0 | 65,060-token lookup, KV footprint 488.62 → 258.68 MiB |
| v0.2 sliding window | Build only the required tail of draft state while the target still reads the full prompt | 129,356-token cold prefill 593.24 → 537.56 s |
| v0.3 | Choose draft length by cost and split small follow-up batches | Four lookups after cache restore, v0.2 policy vs auto in one build, 64.35 → 29.06 s |
| v0.3.1 | Retry a short-lived slowdown before reducing the draft cap | JSON sorting 11 → 7 rounds, 6.51 → 6.19 s, four warm code tasks slower |
| v0.3.2 | Batch uncached prompts more densely | 8K prefill 26.18 → 24.36 s, saving 1.30 s including generation |
| v0.3.2 Vulkan | Retune FFN weight unpacking and reads | 8K prefill 24.86 → 24.35 s, within run variability |
| v0.3.2 Pair | Interleave adjacent rows for prefill and decode | 8K prefill plus generation with drafts 31.31 → 31.38 s |
| v0.3.3 | Move drafting to GPU, split the output head and tune small batches | C++ LRU generation 11.78 → 24.99 tps |
| v0.3.4 | Use Q2_K draft FFN weights with static and dynamic vocabulary slots | Same LRU task 24.99 → 26.58–26.65 tps |
| v0.3.5 | Tune Q3_K and skip unused draft feature work | 8K prefill 23.51 → 20.58 s, LRU 26.50 → 20.97 tps |
| v0.3.5.1 | Tune partial batches and cache dynamic vocabulary rows | A cache-key bug shortened code from 256 to 98 tokens, so timing was excluded |
| v0.3.6 | Offload part of 18 FFN layers to the NPU | 8K prefill cost 1.89 s more on first use and saved 0.49 s on the second |
| v0.3.7 | Raise the GPU submission limit from 100 to 500 nodes | Second GPU-only 8K prefill 20.824 → 20.436 s |
| v0.3.8 | Select GPU-only execution and fix a shared-memory race | 32K prefill 89.75 → 85.67 s with about 3 GiB more free memory |
| v0.3.9–v0.3.9.6 | Screen attention, matrix reads, integer projections and microbatches | v0.3.9.6 at 256 / 512 / 1,024 tokens per batch took 18.094 / 17.682 / 20.261 s for 8K prefill |
| v0.3.9.7 | Use smaller reduction tiles and halve shared memory per group | Median 8K prefill from three processes against v0.3.8, 19.850 → 16.442 s |
| v0.3.9.8 | Combine adjacent reads and reuse scale data | Median 8K prefill 16.442 → 15.716 s under the same protocol |

### Vulkan kernels and long prompts

| Stage | Change | Observed result |
|---|---|---|
| v0.4.0 | Process 512 tokens per matrix tile to reuse unpacked weights | First 8K prefill screen, v0.3.9 vs new tiling and gating, 534.29 → 557.09 tps |
| v0.4.1 | Separate decode changes from optional FastFA | 127,160-token prefill 396.24 → 370.33 s, top choice changed on 1 of 22 short prefixes |
| v0.4.2 | Fuse the Hadamard transform, scaling and quantization, then vary the draft cap | 8K lookup at cap 6 vs 4, 14.92 → 15.88 tps with different output lengths |
| v0.4.3–v0.4.3c | Write the required layout directly and prefetch the next tile | 32K prefill on the regular path, v0.4.2 vs v0.4.3c, 69.51 → 58.21 s |
| v0.4.3d | Select FastFA16 by cache length | Against v0.4.2 FastFA, 128K prefill 388.08 → 322.60 s, generation 14.96 → 9.45 tps |
| v0.4.4–v0.4.4d | Test skipping work, then use tiled, single-pass attention | v0.4.3 vs v0.4.4d, C++ follow-up at 128K 15.91 → 18.08 tps |
| v0.4.5a–v0.4.5c | Test three alternative target FFN quantizations | 128K prefill 438.4 / 381.3 / 371.3 tps for v0.4.4d / v0.4.5a / v0.4.5b. All three v0.4.5 variants were retired |
| v0.4.6–v0.4.6i | Fuse gating and correct Q2_K half-block offsets | The v0.4.6i fix changed a refactor from fail to pass, 14.07 → 17.31 tps |
| v0.4.6j | Exclude invalid KV columns from scaling | Repeated output lengths changed from 643 / 431 / 648 to 643 / 643 / 643 with identical text |
| v0.4.7 initial | Check follow-up cost after tuning prefill | 128K prefill about 293 → 260.48 s, follow-up about 22.26 → 14.19 tps |
| v0.4.7r | Use 32-column attention tiles and retain two of seven decode fusions | Fresh v0.4.6j comparison, 128K prefill 291.20 → 251.11 s, follow-up 17.06 → 17.61 tps |
| v0.4.8 | Stagger matrix reads and revise value-vector loads | Against v0.4.7r, 32K prefill 46.96 → 45.12 s, a separate refactor 19.27 → 16.64 tps |
| v0.4.9 | Use integer dot products with Q4_0 keys | 128K follow-up 22.00 tps vs 19.33 and 19.20 in surrounding runs, no prefill gain |

### Long prefixes, code and Chinese editing

| Stage | Change | Observed result |
|---|---|---|
| v0.5.0 | Split prefix and masked tail, fuse normalization and packing | 128K prefill from v0.4.9 mean 244.44 → 235.28 s, follow-up about 20 → 17.24 tps |
| v0.5.1 | Group queries by KV head to reduce shared memory | 127,178-token prefill 235.53 → 222.43 s, follow-up generation 10.76 → 9.88 s |
| v0.5.2 Chinese | Expand draft vocabulary and batch up to 24 new tokens | Ten follow-ups vs v0.5.1, 29.43 → 25.95 s, all answers correct |
| v0.5.2 code | Verify up to 15 tokens from unambiguous source matches | After the counting fix, regular vs code preset, 42.53 → 49.40 tps over three refactors, 86 → 70 rounds |
| v0.5.3 | Automatically suspend and retry code reuse based on cost | Same build with reuse off vs auto, three refactors 41.99 → 45.47 tps |
| v0.5.4 | Reuse unchanged Chinese passages and recent word choices | Three edits 40.97 → 51.65 tps, 55 → 40 verification rounds |
| v0.5.5 | Calibrate later draft positions and recognize explicit replacements | Nine edits 42.46 → 44.81 tps, acceptance 76.25% → 78.02% |
| v0.5.6 trial | Train a first-position selector over 16 candidates | Eight fresh continuations at a 128K window, 9.26 → 9.28 tps, about 17 ms saved per passage. Not adopted |

**Release v1.0.2 uses the internal v0.5.5 policy.** [Selection criteria](validation.md#选型依据) · [Current settings](../launcher/profile.json) · [Public benchmark](benchmark.md)

The [v1.1.0-rc.6 Windows package](https://github.com/Xtopia5616/coder393-engine-arc-b390/releases/tag/v1.1.0-rc.6) supports multiple requests in one inference process. Run `start-spellbreak.cmd --slots 2` or `--slots 4`. The slots share one target and draft pair and divide the 128K context equally, giving 64K or 32K per slot. The default remains one slot. Multiple clients can use the same server. The launcher prevents a second inference process. See [concurrency tests and limitations](concurrency.md).

For the [Suite v0.1.3 workbench](https://github.com/Xtopia5616/coder393-suite-arc-b390/releases/tag/v0.1.3), extract both packages under the same parent directory. Run `download-spellbreak.cmd` in the engine folder. In the Suite folder, run `suite.cmd doctor --offline --slots 2` to check the installation, then `start.cmd --slots 2`. The workbench loads the model on the first task.

To leave more memory for other applications, use `--cache-ram 512`. The in-memory prompt cache accepts 256, 512, 768 or 1024 MiB. Smaller budgets may evict idle conversations sooner. The model and active KV buffers still occupy memory separately, and the per-slot context stays the same.

Version 1.1.0-rc.6 can compress recent checkpoints inside each idle prompt when the RAM cache comes under pressure. This is lossless, uses no references across prompts and leaves the disk format unchanged. Parallel verification also uses dedicated B390 kernels. Slot assignment and the order of floating-point operations can change the output, even with greedy decoding. On one B390, the same 216 concurrent completions and chat edits took 15.3% less time than rc.4 and produced identical visible text. Strict checks on a separate mixed workload fell from 126/144 to 121/144 with two slots. For long context or one interactive job, start with a single slot. [Timings, controls and failed checks](../benchmarks/b390-parallel/rc6/README.md).

Starting in v1.1.0-rc.5, the parallel runtime can gather the visible KV rows for 257–512 consecutive text tokens from one sequence. Up to 48 tokens from other slots can precede that prompt in the same batch. They keep the dense mask, and the two results are joined in the original order. Incremental decoding and batches that cannot be split safely use the full mask. Temporary INT8 packing uses the magnitude of each signed Q4_0 scale to set its range.

For long, private prompts with `cache_prompt=false`, early draft updates can be skipped if the full sliding window can be rebuilt before checkpointing. The target model still processes the entire prompt.

Rounding changes can alter generated text. Use `--dense-kv` to select the earlier attention path and update the draft model throughout prefill. The launcher separates the two disk cache directories and detects older parallel libraries automatically.

On this B390, two simultaneous fresh 16K prompts took 57.64 s in rc.4 and 43.64 s in rc.5, including the first token. Generating 64 more tokens per client after restoring the same prompts took 3.53 s and 3.82 s respectively. In four concurrent 512-line chat edits with prompt caching enabled, first submission took 84.97 s and 65.64 s. Both versions passed 9 of 12 strict checks. Resubmitting the same chats took 18.60 s and 18.91 s. These are medians from one machine. See the [measurements and failure cases](../benchmarks/b390-parallel/rc5/README.md).

## Verification and licensing

See [validation](validation.md) for the native and Python test commands. All 29 local service regression checks matched the historical daily configuration on the test machine. Historical speed comparisons are workload-specific. Model weights are downloaded separately.

Original work is source-available under [MIT + No Capture 1.1](../LICENSE). Upstream llama.cpp and ggml material retains its [MIT license](../licenses/llama.cpp.txt). See [NOTICE](../NOTICE.md) for the scope.

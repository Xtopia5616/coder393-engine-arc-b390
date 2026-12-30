# coder393-on-intel-arc-b390

[中文首页](../README.md) · [Model files](models.md) · [Build details](../engine/README.md) · [License scope](../NOTICE.md)

Run Muse Glimmer 1.5 30B Coder393 locally on an Intel Arc B390 under Windows x64. This project adds Vulkan kernels, DFlash2 draft verification, Chinese candidate calibration and adaptive span reuse for localized edits to a pinned revision of llama.cpp. Version 1.0.0 carries forward the V5.5 daily configuration. The upstream engine has a separate build number.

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

"""Collect notices for the pinned Windows Vulkan build, offline, from its actual sources."""
import argparse
from pathlib import Path
import re


# Paths are relative to the patched llama.cpp tree. Preserve upstream license files verbatim.
UPSTREAM = {
    "llama.cpp": "LICENSE",
    "llama-ui": "ui/apps/chat/LICENSE",
    "nlohmann-json": "licenses/LICENSE-jsonhpp",
    "shaderc-bundle": "licenses/LICENSE-shaderc",
    "cpp-httplib": "vendor/cpp-httplib/LICENSE",
    "wuffs": "vendor/wuffs/LICENSE",
    "rotate-bits": "vendor/hash/rotate-bits/LICENSE.md",
    "sha256": "vendor/hash/sha256/LICENSE",
    "xxhash": "vendor/hash/xxhash/LICENSE",
}


def _extract(path: Path, pattern: str) -> bytes:
    """Read an embedded license comment from a source file with no standalone notice."""
    match = re.search(pattern, path.read_text(encoding="utf-8"), re.DOTALL)
    if not match:
        raise ValueError(f"Review embedded notice in {path}")
    return (match.group().strip() + "\n").encode("utf-8")


def _vulkan_notice(path: Path) -> bytes:
    # Both forms ship with Khronos headers. Preserve the exact declaration
    # and only accept licenses covered by the Apache 2.0 text below.
    return _extract(path, r"/\*[^/]*?Copyright[^/]*?SPDX-License-Identifier: Apache-2\.0(?: OR MIT)?\s*\*/")


def export_notices(build: Path, dest: Path) -> list[Path]:
    """Return newly written files. build is engine/build.ps1's -WorkDir."""
    source, cmake = Path(build) / "llama.cpp", Path(build) / "cmake"
    cache = (cmake / "CMakeCache.txt").read_text(encoding="utf-8")
    settings = dict(re.findall(r"^(\w+):\w+=(.*)$", cache, re.MULTILINE))
    shaderc = Path(settings.get("B390_SHADERC_ROOT") or cmake / "vk-shaderc")
    vulkan = Path(settings["Vulkan_INCLUDE_DIR"]) / "vulkan"
    files = {name: (source / path).read_bytes() for name, path in UPSTREAM.items()}

    # The linked shaderc_combined archive includes glslang and SPIRV-Tools.
    for name in ("shaderc", "glslang", "spirv-tools", "spirv-headers"):
        dep = shaderc / "_deps" / (name + "-src")
        path = dep / ("LICENSE.txt" if name == "glslang" else "LICENSE")
        files[name] = path.read_bytes()
        if (dep / "NOTICE").is_file():
            files[name + "-NOTICE"] = (dep / "NOTICE").read_bytes()
    headers = [
        _vulkan_notice(vulkan / name)
        for name in ("vk_platform.h", "vulkan_core.h")
    ]
    files["vulkan-headers"] = b"".join(headers) + b"\n" + files["shaderc"]

    vendor = source / "vendor"
    files["miniaudio"] = _extract(vendor / "miniaudio/miniaudio.h",
                                  r"This software is available as a choice of the following licenses.*?(?=\*/)")
    files["subprocess"] = _extract(vendor / "sheredom/subprocess.h", r"/\*\s+This is free and unencumbered.*?\*/")
    files["sha1"] = _extract(vendor / "hash/sha1/sha1.h", r"/\*\s+SHA-1 in C.*?\*/")
    files["xxhash-header"] = _extract(vendor / "hash/xxhash/xxhash.h", r"\A/\*.*?\*/")
    cpu = source / "ggml/src/ggml-cpu"
    files["llamafile-sgemm"] = _extract(cpu / "llamafile/sgemm.cpp", r"\A// Copyright .*?// SOFTWARE\.")
    yarn = _extract(cpu / "ops.cpp", r"// YaRN algorithm[^\n]*\n// MIT licensed\. Copyright[^\n]*")
    files["yarn"] = yarn + b"\n" + _extract(source / "LICENSE", r"Permission is hereby granted.*")

    paths = [Path(dest) / (name + ".txt") for name in files]
    for path, data in zip(paths, files.values()):
        if path.exists():
            raise FileExistsError(path)
        if not data.strip() or b"\x00" in data:
            raise ValueError(f"Invalid notice for {path.name}")
    Path(dest).mkdir(parents=True, exist_ok=True)
    for path, data in zip(paths, files.values()):
        with path.open("xb") as handle:
            handle.write(data)
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True, help="CMake work directory passed to -WorkDir")
    parser.add_argument("--out", type=Path, required=True, help="Fresh directory for third-party notices")
    args = parser.parse_args()
    print(f"Exported {len(export_notices(args.build, args.out))} notices.")

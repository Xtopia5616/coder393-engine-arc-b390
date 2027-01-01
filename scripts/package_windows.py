"""Build the Windows runtime ZIP from an existing, verified x64 Release build."""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from launcher import run
from scripts.runtime_notices import export_notices

# https://www.python.org/downloads/release/python-31411/
PYTHON_ZIP = "python-3.14.11-embed-amd64.zip"
PYTHON_SHA256 = "52b9775fe08eb7344068fb2ea161482cd78fdccbbe921603271cd60aaaec5964"
APP_FILES = (
    "VERSION", "LICENSE", "NOTICE.md", "licenses/llama.cpp.txt",
    "launcher/__init__.py", "launcher/ram_guard.py", "launcher/run.py", "launcher/profile.json",
    "scripts/models.py", "scripts/smoke.py", "scripts/check_lines.py",
    "scripts/compare.py", "scripts/workloads.py", "scripts/prefill.py",
    "scripts/concurrency.py", "scripts/report_parallel.py", "scripts/probe_slots.py",
    "scripts/peer_isolation.py", "scripts/disk_reuse.py", "scripts/warm_peers.py",
    "scripts/staggered.py", "scripts/first_scores.py", "scripts/gpu_memory.py", "scripts/gpu_memory.ps1",
    "scripts/resident.py", "scripts/cache_rotation.py", "scripts/batch_probe.py",
    "scripts/admission.py", "scripts/byte_scores.py",
    "scripts/http_probe.py", "scripts/probe_run.py", "scripts/turn_edges.py",
    "scripts/turn_work.py", "scripts/warm_switch.py", "scripts/draft_edges.py",
)
WINDOWS_FILES = (
    "start.cmd", "download-models.cmd", "start-spellbreak.cmd", "download-spellbreak.cmd",
    "smoke-test.cmd", "prefill-test.cmd", "README.txt",
)
BINARIES = ("llama-server.exe", *run.RUNTIME_LIBS)


def embedded_python(path):
    blob = path.read_bytes()
    if sha256(blob).hexdigest() != PYTHON_SHA256:
        raise ValueError(f"Unexpected Python distribution. Use the official {PYTHON_ZIP}.")
    with ZipFile(BytesIO(blob)) as archive:
        return {"python/"+name: archive.read(name) for name in archive.namelist()}


def add_build(files, build, runtime=None):
    # Only the nine runtime files are needed. Never collect models, caches, logs or build trees.
    runtime = runtime or run.SERVER.parent
    if run.runtime_version(runtime / "llama-server.exe") != run.version():
        raise ValueError("Runtime VERSION differs from source VERSION")
    for name in BINARIES:
        data = (build / "cmake" / "bin" / name).read_bytes()
        if not data.startswith(b"MZ") or data != (runtime / name).read_bytes():
            raise ValueError(f"{name} differs from the installed build")
        files["runtime/"+name] = data
    with TemporaryDirectory() as temp:
        for notice in export_notices(build, Path(temp)):
            files["licenses/third-party/"+notice.name] = notice.read_bytes()


def archive_bytes(files, folder):
    manifest = "".join(f"{sha256(data).hexdigest()}  {key}\n" for key, data in sorted(files.items()))
    output = BytesIO()
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as z:
        for name, data in sorted({**files, "SHA256SUMS.txt": manifest.encode()}.items()):
            parts = name.split("/")
            if (set(parts) & {"", ".", ".."} or "\\" in name or ":" in name
                    or name.lower().endswith((".gguf", ".log", ".bin", ".pdb", ".partial"))):
                raise ValueError(f"Unexpected package entry: {name}")
            info = ZipInfo(folder+"/"+name)
            info.create_system = 0
            info.external_attr = 0x20
            z.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=6)
    return output.getvalue()


def package(build, python_zip, out, runtime=None):
    files = {name: (ROOT / name).read_bytes() for name in APP_FILES}
    files.update(embedded_python(python_zip))
    add_build(files, build, runtime)
    portable = ROOT / "packaging" / "windows"
    files["launcher/portable.py"] = (portable / "portable.py").read_bytes()
    for name in WINDOWS_FILES:
        files[name] = (portable / name).read_text(encoding="utf-8").replace("\n", "\r\n").encode()
    files["models/README.txt"] = (
        b"Original: target.gguf + draft.gguf (download-models.cmd)\r\n"
        b"Spellbreak: spellbreak.gguf + draft.gguf (download-spellbreak.cmd)\r\n"
        b"Both presets share one draft.gguf. See ..\\README.txt.\r\n"
    )
    name = f"coder393-engine-arc-b390-v{run.version()}-windows-x64.zip"
    archive = archive_bytes(files, "coder393-engine-arc-b390")
    digest = f"{sha256(archive).hexdigest()}  {name}\n"
    out.mkdir(parents=True, exist_ok=True)
    target, checksum = out / name, out / (name+".sha256")
    if target.exists() or checksum.exists():
        raise FileExistsError("Choose a new --out directory to preserve the existing package")
    with target.open("xb") as f:
        f.write(archive)
    with checksum.open("x", encoding="ascii", newline="\n") as f:
        f.write(digest)
    print(digest, end="")
    print(f"{len(files)+1} files, {len(archive):,} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT/"build", help="engine/build.ps1 -WorkDir")
    parser.add_argument("--runtime-dir", type=Path, help="engine/build.ps1 -RuntimeDir")
    parser.add_argument("--python-zip", type=Path, default=ROOT/"build"/PYTHON_ZIP)
    parser.add_argument("--out", type=Path, default=ROOT/"dist")
    args = parser.parse_args()
    package(args.build, args.python_zip, args.out, args.runtime_dir)

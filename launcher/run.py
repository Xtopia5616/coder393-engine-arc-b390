"""Coder393 Vulkan + DFlash2 for Intel Arc B390."""

import argparse
from contextlib import contextmanager
import ctypes
from ctypes import wintypes
import errno
import json
import mmap
import os
from pathlib import Path
import signal
import socket
import struct
import subprocess
import sys
import threading
import time

if __package__:
    from .ram_guard import STOP_MIB, monitor
else:
    from ram_guard import STOP_MIB, monitor


ROOT = Path(__file__).resolve().parents[1]
NAME = "Coder393 Vulkan + DFlash2 for Intel Arc B390"
SERVER = ROOT / "runtime" / "llama-server.exe"
PARALLEL_SERVER = SERVER.parent / "parallel" / SERVER.name
MODEL = ROOT / "models" / "target.gguf"
SPELLBREAK = ROOT / "models" / "spellbreak.gguf"
SPELLBREAK_SIZE = 13813944800
# Both Q3 targets have the same byte size. Identify the pinned merge by its
# GGUF string field before overriding its name. Full SHA checks live in models.py.
_SPELLBREAK_NAME = b"Coder393_Sb05_Bf16"
_SPELLBREAK_FIELD = (struct.pack("<Q", len(b"general.name")) + b"general.name"
                     + struct.pack("<IQ", 8, len(_SPELLBREAK_NAME)) + _SPELLBREAK_NAME)
SPELLBREAK_ALIAS = "Coder393-Spellbreak"
ORIGINAL_ALIAS = "Coder393-Original"
DRAFT = ROOT / "models" / "draft.gguf"
HOST = "127.0.0.1"
PORT = 8093
SERVER_GATE = r"Local\Coder393-B390-Server"
CONTEXTS = (8192, 16384, 32768, 65536, 131072)
EFFORTS = ("low", "medium", "high", "xhigh")
SLOTS = (1, 2, 4)
CACHE_RAM_MIB = (256, 512, 768, 1024)
PROFILE_PREFIXES = ("CODER_", "GGML_VK_")
RUNTIME_LIBS = ("llama-server-impl.dll", "llama-common.dll", "llama.dll", "ggml.dll",
                "ggml-base.dll", "ggml-cpu.dll", "ggml-vulkan.dll", "mtmd.dll")


def version() -> str:
    return (ROOT / "VERSION").read_text(encoding="utf-8").strip()


def runtime_version(exe) -> str:
    """A side-by-side installation may keep the previous single-slot release."""
    marker = Path(exe).with_name("VERSION")
    return marker.read_text(encoding="utf-8").strip() if marker.is_file() else version()


def _feature(server, name, *libraries):
    """Keep older side-by-side runtimes on their original attention path."""
    for filename in libraries:
        try:
            with server.with_name(filename).open("rb") as f:
                if not os.fstat(f.fileno()).st_size:
                    return False
                with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as image:
                    if image.find(name) < 0:
                        return False
        except (OSError, ValueError):
            return False
    return True


def command(port=PORT, *, context=CONTEXTS[-1], server=None, model=None, draft=DRAFT,
            disk_cache=None, trace=False, spellbreak=False, reasoning_effort="low", slots=1, dense_kv=False,
            cache_ram=CACHE_RAM_MIB[-1]):
    """Build an argument vector and child environment without starting a process."""
    if not 1 <= port <= 65535:
        raise ValueError("Port must be between 1 and 65535")
    if context not in CONTEXTS:
        raise ValueError(f"Context must be one of {CONTEXTS}")
    if reasoning_effort not in EFFORTS:
        raise ValueError(f"Reasoning effort must be one of {EFFORTS}")
    if type(slots) is not int or slots not in SLOTS:
        raise ValueError(f"Slots must be one of {SLOTS}")
    if type(cache_ram) is not int or cache_ram not in CACHE_RAM_MIB:
        raise ValueError(f"Prompt cache budget must be one of {CACHE_RAM_MIB} MiB")

    if server is None:
        # A side-by-side installation leaves the pinned single-slot binary intact.
        server = PARALLEL_SERVER if slots > 1 and PARALLEL_SERVER.is_file() else SERVER
    if model is None:
        model = SPELLBREAK if spellbreak else MODEL
    server = Path(server).expanduser().resolve()
    model = Path(model).expanduser().resolve()
    draft = Path(draft).expanduser().resolve()
    cmd = [
        str(server), "-m", str(model), "-ngl", "99", "-np", str(slots), "-c", str(context),
        "-lv", "4", "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0",
        "-ctkd", "q4_0", "-ctvd", "q4_0", "-b", "512", "-ub", "512",
        "--host", HOST, "--port", str(port), "--reasoning-effort", reasoning_effort,
        "-t", "16", "-tb", "16", "--cache-ram", str(cache_ram), "--cache-prompt",
        "--ctx-checkpoints", "6", "--spec-type", "draft-dflash2", "-md", str(draft),
        "-ngld", "99", "--spec-draft-n-max", "15",
    ]
    # Only use packed rows when *both* the graph and Vulkan backend support
    # them. Different attention arithmetic must not share persisted states.
    compact = slots > 1 and not dense_kv and _feature(
        server, b"CODER_B390_PREFILL_ROWS", "llama.dll", "ggml-vulkan.dll")
    if slots > 1:
        cmd += ["--kv-unified", "--kv-unified-per-slot", str(context // slots)]
        if disk_cache is not None:
            namespace = f"slots-{slots}-ctx-{context}" + ("-rows-v1" if compact else "")
            disk_cache = Path(disk_cache) / namespace
    if disk_cache is not None:
        cmd += ["--cache-disk", str(Path(disk_cache).expanduser().resolve()),
                "--cache-disk-max-size", "4096", "--cache-disk-min-tokens", "4096"]
    cmd += ["--spec-draft-sampling", "greedy"]

    # Versioned variable names are part of the patched engine's interface.
    profile = json.loads(Path(__file__).with_name("profile.json").read_text(encoding="utf-8"))
    if not isinstance(profile, dict) or not all(
        key.startswith(PROFILE_PREFIXES) and isinstance(value, str) for key, value in profile.items()
    ):
        raise ValueError("Invalid engine profile")
    env = {k: v for k, v in os.environ.items()
           if not k.upper().startswith((*PROFILE_PREFIXES, "LLAMA_ARG_")) and k.upper() != "LLAMA_KV_ROWS_DISABLE"}
    env.update(profile)
    if slots > 1:
        env["CODER_B390_PARALLEL"] = str(slots)
        env["CODER_B390_SHARE"] = "1"
        if compact:
            env["CODER_B390_PREFILL_ROWS"] = "1"
        else:
            env["LLAMA_KV_ROWS_DISABLE"] = "1"
        if compact and _feature(server, b"CODER_B390_COLD_TAIL", "llama-server-impl.dll"):
            env["CODER_B390_COLD_TAIL"] = "1"
    env["CODER_VK_CACHE_PATH"] = str(server.with_name("vk_pipeline_cache.bin"))
    if spellbreak:
        # The merge retains the original tokenizer and output tensor. Match the
        # CJK draft-head name check in memory and expose the real preset via API.
        cmd += ["--override-kv", "general.name=str:Muse-Glimmer-1.5-30B-Coder393-EfficientThink",
                "--alias", SPELLBREAK_ALIAS]
        env["CODER_B390_LINE_EOM"] = "1"
    if trace:
        env["CODER_V3_TRACE"] = "1"
    return cmd, env


def validate_parallel(cmd):
    if cmd[cmd.index("-np") + 1] == "1":
        return
    server = Path(cmd[0])
    for name in ("llama-server-impl.dll", "llama-common.dll", "ggml-vulkan.dll"):
        if not _feature(server, b"CODER_B390_PARALLEL", name) or (
                name == "llama-server-impl.dll" and not _feature(server, b"CODER_B390_SHARE", name)):
            raise ValueError(f"{name} lacks the B390 multi-slot profile. Build the current engine "
                             "or use --slots 1 with the v1.0.2 runtime.")


def validate_files(cmd, *, full=False):
    server = Path(cmd[0])
    models = [Path(cmd[cmd.index(k) + 1]) for k in ("-m", "-md")]
    libraries = RUNTIME_LIBS if full else ("ggml-vulkan.dll",)
    for path in (server, *(server.with_name(name) for name in libraries), *models):
        if not path.is_file():
            raise FileNotFoundError(f"Missing file: {path}")
    for path in models:
        with path.open("rb") as f:
            prefix = f.read(4096)
            if path == models[0]:
                is_merge = _SPELLBREAK_FIELD in prefix
            if not prefix.startswith(b"GGUF"):
                raise ValueError(f"Invalid GGUF header: {path}")
    if "--alias" in cmd and cmd[cmd.index("--alias") + 1] == SPELLBREAK_ALIAS:
        if models[0].stat().st_size != SPELLBREAK_SIZE:
            raise ValueError(f"Expected the {SPELLBREAK_SIZE:,}-byte Spellbreak Q3 GGUF: {models[0]}")
        if not is_merge:
            raise ValueError("Expected Spellbreak Q3 metadata. Use the original launcher for nerkyor's GGUF.")
    elif is_merge:
        raise ValueError("This is the Spellbreak GGUF. Use start-spellbreak.cmd or pass --spellbreak.")


def wait_for_server(proc, sample, stop=None):
    """Keep checking RAM while the server drains pending cache writes on Ctrl+C."""
    deadline = None
    while proc.poll() is None:
        try:
            timeout = sample()
            if deadline is None and stop is not None and stop.is_set():
                raise KeyboardInterrupt
            if deadline is not None and time.monotonic() >= deadline:
                print("Server shutdown timed out. Forcing exit.", file=sys.stderr)
                return 130
            return proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            continue
        except KeyboardInterrupt:
            if proc.poll() is not None:
                return proc.returncode
            if deadline is not None:
                return 130
            proc.send_signal(signal.CTRL_BREAK_EVENT)
            deadline = time.monotonic() + 120
            print("Waiting for shutdown. Press Ctrl+C again to force exit.", flush=True)
    return proc.returncode


def stop_on_pipe_close(pipe, stop):
    """A managed launch owns one stdin pipe. Parent exit also closes it."""
    try:
        while pipe.read(1):
            pass
    finally:
        stop.set()


@contextmanager
def exclusive_server():
    """Serialize simultaneous starts on different ports, including Suite and CLI."""
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
    kernel.CreateMutexW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    ctypes.set_last_error(0)
    handle = kernel.CreateMutexW(None, False, SERVER_GATE)
    error = ctypes.get_last_error()
    if not handle:
        raise ctypes.WinError(error)
    try:
        if error == 183:  # ERROR_ALREADY_EXISTS
            raise OSError("A Coder393 server is already starting or running.")
        listing = subprocess.check_output([
            str(Path(os.environ["SystemRoot"]) / "System32" / "tasklist.exe"),
            "/FI", "IMAGENAME eq llama-server.exe", "/NH"], timeout=10)
        if b"llama-server.exe" in listing.lower():
            raise OSError("An existing llama-server is running. Connect to it or stop it first.")
        yield
    finally:
        kernel.CloseHandle(handle)


def prepare_cache(cmd):
    """The server expects its exact disk directory to exist when parsing CLI arguments."""
    if "--cache-disk" in cmd:
        Path(cmd[cmd.index("--cache-disk") + 1]).mkdir(parents=True, exist_ok=True)


def run_service(cmd, env, *, managed=False):
    if sys.platform != "win32":
        raise OSError("The live launcher requires Windows")
    port = int(cmd[cmd.index("--port") + 1])
    with socket.socket() as sock:
        try:
            sock.bind((HOST, port))
        except OSError as exc:
            if exc.errno == errno.EADDRINUSE or getattr(exc, "winerror", None) == 10048:
                raise OSError(f"Port {port} is already in use. Stop the existing server with Ctrl+C first.") from exc
            raise
    if managed and (sys.stdin is None or sys.stdin.isatty()):
        raise ValueError("--managed requires a stdin control pipe")
    validate_parallel(cmd)
    with exclusive_server(), monitor() as sample:
        sample()
        prepare_cache(cmd)
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
                                stdin=subprocess.DEVNULL if managed else None)
        try:
            stop = None
            if managed:
                stop = threading.Event()
                threading.Thread(target=stop_on_pipe_close, args=(sys.stdin.buffer.raw, stop),
                                 daemon=True).start()
            return wait_for_server(proc, sample, stop)
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=15)


def parser():
    ap = argparse.ArgumentParser(description=NAME, allow_abbrev=False)
    ap.add_argument("--version", action="version", version=f"{NAME} {version()}")
    ap.add_argument("--spellbreak", action="store_true",
                    help="use the premerged Spellbreak Q3 profile with the same DFlash2 draft")
    ap.add_argument("--model", type=Path,
                    help="target GGUF (default models/target.gguf or models/spellbreak.gguf with --spellbreak)")
    ap.add_argument("--draft", type=Path, default=DRAFT, help="DFlash2 GGUF (default models/draft.gguf)")
    ap.add_argument("--server", type=Path, help="patched runtime/llama-server.exe (auto-selects parallel/ if installed)")
    ap.add_argument("--port", type=int, default=PORT, help=f"loopback port (default {PORT})")
    ap.add_argument("--context", type=int, choices=CONTEXTS, default=CONTEXTS[-1],
                    help="total context window in tokens (default 131072)")
    ap.add_argument("--slots", type=int, choices=SLOTS, default=1,
                    help="concurrent requests sharing total context (default 1)")
    ap.add_argument("--dense-kv", action="store_true",
                    help="use the previous dense attention and full draft updates with multiple slots")
    ap.add_argument("--cache-ram", type=int, choices=CACHE_RAM_MIB, default=CACHE_RAM_MIB[-1],
                    help="RAM prompt cache budget in MiB (default 1024). Smaller caches evict old prompts sooner")
    ap.add_argument("--disk-cache", type=Path, metavar="DIR",
                    help="opt in to persistent prompt caching in a private directory")
    ap.add_argument("--trace", action="store_true", help="log detailed engine events for diagnostics")
    ap.add_argument("--reasoning-effort", choices=EFFORTS, default="low",
                    help="default chat reasoning effort (per-request override supported)")
    ap.add_argument("--managed", action="store_true", help="Suite host mode: shutdown on stdin EOF")
    action = ap.add_mutually_exclusive_group()
    action.add_argument("--dry-run", action="store_true", help="preview command and profile without reading models")
    action.add_argument("--check", action="store_true", help="check local paths and GGUF headers without inference")
    return ap


def main(argv=None):
    args = vars(parser().parse_args(argv))
    preview = args.pop("dry_run")
    check = args.pop("check")
    managed = args.pop("managed")
    try:
        cmd, env = command(**args)
        if managed and not args["spellbreak"] and args["model"] is None:
            # Use the same stable name as the local Start-Coder393-Original
            # entry. A normal start.cmd retains the upstream model name.
            cmd += ["--alias", ORIGINAL_ALIAS]
        preset = " | Spellbreak Q3" if args["spellbreak"] else (
            " | Original Q3" if args["model"] is None else f" | {args['model'].name}")
        build = runtime_version(cmd[0])
        runtime = f" | runtime {build}" if build != version() else ""
        print(f"{NAME} {version()}{runtime}{preset} | {HOST}:{args['port']} | ctx={args['context']} "
              f"| slots={args['slots']} x {args['context']//args['slots']} "
              f"| cache={'disk' if args['disk_cache'] else 'RAM'} | RAM floor {STOP_MIB} MiB", flush=True)
        if preview:
            print(subprocess.list2cmdline(cmd))
            print(json.dumps({k: v for k, v in env.items()
                              if k.startswith(PROFILE_PREFIXES) or k == "LLAMA_KV_ROWS_DISABLE"}, indent=2))
            return 0
        validate_files(cmd, full=check)
        if check:
            validate_parallel(cmd)
            print("Server, eight runtime DLLs and both GGUF headers found.")
            verify = ["python/python.exe" if (ROOT / "python/python.exe").is_file() else "python", "-B", "scripts/models.py"]
            if args["spellbreak"]:
                verify.append("--spellbreak")
            if args["model"] is not None:
                verify += ["--model", str(args["model"])]
            if args["draft"] != DRAFT:
                verify += ["--draft", str(args["draft"])]
            print(f"Run {subprocess.list2cmdline(verify)} for SHA-256 verification. "
                  "This check does not test GPU dispatch.")
            return 0
        return run_service(cmd, env, managed=managed)
    except MemoryError as exc:
        print(exc, file=sys.stderr)
        return 12
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

"""Coder393 Vulkan + DFlash2 for Intel Arc B390."""

import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

if __package__:
    from .ram_guard import STOP_MIB, monitor
else:
    from ram_guard import STOP_MIB, monitor


ROOT = Path(__file__).resolve().parents[1]
NAME = "Coder393 Vulkan + DFlash2 for Intel Arc B390"
SERVER = ROOT / "runtime" / "llama-server.exe"
MODEL = ROOT / "models" / "target.gguf"
DRAFT = ROOT / "models" / "draft.gguf"
HOST = "127.0.0.1"
PORT = 8093
CONTEXTS = (8192, 16384, 32768, 65536, 131072)
PROFILE_PREFIXES = ("CODER_", "GGML_VK_")
RUNTIME_LIBS = ("llama-server-impl.dll", "llama-common.dll", "llama.dll", "ggml.dll",
                "ggml-base.dll", "ggml-cpu.dll", "ggml-vulkan.dll", "mtmd.dll")


def version() -> str:
    return (ROOT / "VERSION").read_text(encoding="utf-8").strip()


def command(port=PORT, *, context=CONTEXTS[-1], server=SERVER, model=MODEL, draft=DRAFT,
            disk_cache=None, trace=False):
    """Build an argument vector and child environment without starting a process."""
    if not 1 <= port <= 65535:
        raise ValueError("Port must be between 1 and 65535")
    if context not in CONTEXTS:
        raise ValueError(f"Context must be one of {CONTEXTS}")

    server = Path(server).expanduser().resolve()
    model = Path(model).expanduser().resolve()
    draft = Path(draft).expanduser().resolve()
    cmd = [
        str(server), "-m", str(model), "-ngl", "99", "-np", "1", "-c", str(context),
        "-lv", "4", "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0",
        "-ctkd", "q4_0", "-ctvd", "q4_0", "-b", "512", "-ub", "512",
        "--host", HOST, "--port", str(port), "--reasoning-effort", "low",
        "-t", "16", "-tb", "16", "--cache-ram", "1024", "--cache-prompt",
        "--ctx-checkpoints", "6", "--spec-type", "draft-dflash2", "-md", str(draft),
        "-ngld", "99", "--spec-draft-n-max", "15",
    ]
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
           if not k.upper().startswith((*PROFILE_PREFIXES, "LLAMA_ARG_"))}
    env.update(profile)
    env["CODER_VK_CACHE_PATH"] = str(server.with_name("vk_pipeline_cache.bin"))
    if trace:
        env["CODER_V3_TRACE"] = "1"
    return cmd, env


def validate_files(cmd, *, full=False):
    server = Path(cmd[0])
    models = [Path(cmd[cmd.index(k) + 1]) for k in ("-m", "-md")]
    libraries = RUNTIME_LIBS if full else ("ggml-vulkan.dll",)
    for path in (server, *(server.with_name(name) for name in libraries), *models):
        if not path.is_file():
            raise FileNotFoundError(f"Missing file: {path}")
    for path in models:
        with path.open("rb") as f:
            if f.read(4) != b"GGUF":
                raise ValueError(f"Invalid GGUF header: {path}")


def wait_for_server(proc, sample):
    """Keep checking RAM while the server drains pending cache writes on Ctrl+C."""
    deadline = None
    while proc.poll() is None:
        try:
            timeout = sample()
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


def run_service(cmd, env):
    if sys.platform != "win32":
        raise OSError("The live launcher requires Windows")
    with socket.socket() as sock:
        sock.bind((HOST, int(cmd[cmd.index("--port") + 1])))
    with monitor() as sample:
        sample()
        if "--cache-disk" in cmd:
            Path(cmd[cmd.index("--cache-disk") + 1]).mkdir(parents=True, exist_ok=True)
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        try:
            return wait_for_server(proc, sample)
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=15)


def parser():
    ap = argparse.ArgumentParser(description=NAME, allow_abbrev=False)
    ap.add_argument("--version", action="version", version=f"{NAME} {version()}")
    ap.add_argument("--model", type=Path, default=MODEL, help="target GGUF (default models/target.gguf)")
    ap.add_argument("--draft", type=Path, default=DRAFT, help="DFlash2 GGUF (default models/draft.gguf)")
    ap.add_argument("--server", type=Path, default=SERVER, help="patched runtime/llama-server.exe")
    ap.add_argument("--port", type=int, default=PORT, help=f"loopback port (default {PORT})")
    ap.add_argument("--context", type=int, choices=CONTEXTS, default=CONTEXTS[-1],
                    help="context window in tokens (default 131072)")
    ap.add_argument("--disk-cache", type=Path, metavar="DIR",
                    help="opt in to persistent prompt caching in a private directory")
    ap.add_argument("--trace", action="store_true", help="log detailed engine events for diagnostics")
    action = ap.add_mutually_exclusive_group()
    action.add_argument("--dry-run", action="store_true", help="preview command and profile without reading models")
    action.add_argument("--check", action="store_true", help="check local paths and GGUF headers without inference")
    return ap


def main(argv=None):
    args = vars(parser().parse_args(argv))
    preview = args.pop("dry_run")
    check = args.pop("check")
    try:
        cmd, env = command(**args)
        print(f"{NAME} {version()} | {HOST}:{args['port']} | ctx={args['context']} "
              f"| cache={'disk' if args['disk_cache'] else 'RAM'} | RAM floor {STOP_MIB} MiB", flush=True)
        if preview:
            print(subprocess.list2cmdline(cmd))
            print(json.dumps({k: v for k, v in env.items() if k.startswith(PROFILE_PREFIXES)}, indent=2))
            return 0
        validate_files(cmd, full=check)
        if check:
            print("Server, eight runtime DLLs and both GGUF headers found.")
            print("Run scripts/models.py for SHA-256 verification. This check does not test GPU dispatch.")
            return 0
        return run_service(cmd, env)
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

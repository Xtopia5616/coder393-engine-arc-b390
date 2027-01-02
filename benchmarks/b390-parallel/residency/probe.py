"""Measure slot reuse and checkpoint counts on the same independent histories.

Run on Windows from an engine checkout. psutil is used for this experiment only.
The experiment uses the normal process lock, GPU checks and physical RAM guard.
Use --serve alone to try the settings with a local client on port 8093.
"""
import argparse
from contextlib import closing, contextmanager
from pathlib import Path
import socket
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from launcher import run
from scripts import resident
from scripts.batch_probe import Connections, suffixes
from scripts.compare import binary_id, check_idle, save_report, service


def fixed(base, slots):
    history = [resident.history(base, 1536, i) for i in range(slots)]
    segments = list(suffixes(base, slots, "code"))

    def append(n, offset=0):
        return [before + extra[offset:offset+n]
                for before, extra in zip(history, segments, strict=True)]

    yield "prefill", history
    yield "append16", append(16)
    yield "append128", append(144)
    yield "append16", append(160)
    yield "append192", append(352)
    yield "append16", append(368)
    yield "edit128", [a[:-128] + b[444:572] for a, b in zip(append(368), segments, strict=True)]
    yield "edit352", append(368, 600)
    yield "editAllSuffix", append(368, 998)
    yield "revisit", append(368)
    yield "backToOriginal", history
    yield "append16", append(16)
    yield "append128", append(144)


def rotation(base, slots):
    # Two copies per slot with different first tokens, no model replies.
    history = [resident.history(base, 768, i) for i in range(slots)]
    segments = list(suffixes(base, slots, "code"))
    for turn, amount in enumerate((0, 16, 96, 112)):
        for group in range(2):
            yield f"visit{turn}-{group}", [
                [43+group] + a[1:] + b[:amount] for a, b in zip(history, segments, strict=True)]

    # Edit a prefix which no longer fits in the 2048-token sliding window.
    history = [resident.history(base, 3072, i) for i in range(slots)]
    yield "long", history
    yield "longAppend", [a + b[:16] for a, b in zip(history, segments, strict=True)]
    yield "longEdit", [a[:-128] + b[100:228] for a, b in zip(history, segments, strict=True)]
    yield "longEdit512", [a[:-512] + b[500:1012] for a, b in zip(history, segments, strict=True)]
    yield "longRevisit", history


def memory(proc):
    info = proc.memory_info()
    return dict(private=info.private//1024, rss=info.rss//1024)


@contextmanager
def measure(data):
    import psutil

    proc, = [p for p in psutil.Process().children() if p.name().lower() == "llama-server.exe"]
    data["atReady"] = memory(proc)
    end = threading.Event()

    def watch():
        while not end.is_set():
            try:
                current = memory(proc)
            except psutil.NoSuchProcess:
                return
            data["peakPrivate"] = max(current["private"], data.get("peakPrivate", 0))
            data["peakRSS"] = max(current["rss"], data.get("peakRSS", 0))
            data["samples"] = data.get("samples", 0) + 1
            end.wait(.04)

    worker = threading.Thread(target=watch, daemon=True)
    worker.start()
    try:
        yield proc
    finally:
        end.set()
        worker.join()


def options(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--serve", action="store_true", help="run on loopback until Ctrl+C")
    action.add_argument("--workload", choices=("fixed", "rotation"))
    action.add_argument("--check", action="store_true", help="validate the local files without starting a model")
    parser.add_argument("--out", type=Path, help="new directory for the measurement and server log")
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--batch", type=int, choices=(256, 512), default=512)
    parser.add_argument("--checkpoints", type=int, choices=(2, 3, 4, 6), default=6)
    parser.add_argument("--keep-idle", action="store_true")
    parser.add_argument("--slots", type=int, choices=(2, 4), default=4)
    args = parser.parse_args(argv)
    if bool(args.workload) != bool(args.out):
        parser.error("--out and --workload must be used together")
    return args


def command(args, port):
    cmd, env = run.command(server=args.server.resolve(strict=True), spellbreak=True, port=port,
                           context=65536, slots=args.slots, cache_ram=256)
    for key, value in (("--ctx-checkpoints", args.checkpoints), ("-b", args.batch), ("-ub", args.batch)):
        cmd[cmd.index(key)+1] = str(value)
    if args.keep_idle:
        cmd.append("--no-cache-idle-slots")
    return cmd, env


def main(argv=None):
    args = options(argv)
    port = run.PORT
    if args.workload:
        import psutil
        with socket.socket() as s:
            s.bind((run.HOST, 0))
            port = s.getsockname()[1]
    cmd, env = command(args, port)
    run.validate_files(cmd, full=True)
    run.validate_parallel(cmd)
    runtime = run.runtime_version(cmd[0])
    print(f"Experimental | runtime {runtime} | Spellbreak | {run.HOST}:{port} | {args.slots} slots "
          f"| 65536 total | cache 256 MiB | checkpoints {args.checkpoints} | keep idle {args.keep_idle} "
          f"| batch {args.batch} | RAM floor {run.STOP_MIB} MiB", flush=True)
    if args.check:
        return 0
    check_idle()
    if args.serve:
        return run.run_service(cmd, env)

    folder = args.out
    folder.mkdir(parents=True, exist_ok=False)
    data = dict(profile="b390", slots=args.slots, context=65536, cacheMiB=256, checkpoints=args.checkpoints,
                keepIdle=args.keep_idle, workload=args.workload, batchTokens=args.batch, runtime=runtime,
                files=binary_id(Path(cmd[0])), initialFreeMiB=psutil.virtual_memory().available//1048576,
                complete=False, cases=[])
    path = folder / "run.json"
    save_report(path, data, indent=1)
    schedule = rotation if args.workload == "rotation" else fixed
    try:
        with (service(cmd, env, folder/"server.log", data) as (_, base),
              measure(data) as proc,
              closing(Connections(port, args.slots, reuse=False)) as clients):
            for name, inputs in schedule(base, args.slots):
                queries = [resident.request(i, v, 8) for i, v in enumerate(inputs)]
                start = time.perf_counter()
                replies = clients.together(queries)
                elapsed = round((time.perf_counter() - start)*1000, 3)
                rows = [resident.result(q, r) for q, r in zip(queries, replies, strict=True)]
                data["cases"].append(dict(phase=name, ms=elapsed, **memory(proc), rows=rows))
                print(name, elapsed, [x["prompt"] for x in rows], flush=True)
                save_report(path, data, indent=1)
        data["complete"] = True
    except MemoryError:
        data["reason"] = "physical RAM guard"
        raise
    finally:
        save_report(path, data, indent=1)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except MemoryError as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(12)
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (OSError, ValueError) as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(1)

"""Cold and warm server processes, with an isolated temporary disk prompt cache."""
import argparse
import json
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from launcher import run
from scripts.compare import binary_id, check, check_idle, service
from scripts.concurrency import burst


def validate(cold, warm, restored):
    for batch in (cold, warm):
        check(not batch["failed"], "The fixed test values were not reproduced")
        check([row["name"] for row in batch["rows"]] == ["key0", "key1"], "Different requests")
    pairs = list(zip(cold["rows"], warm["rows"]))
    check(all(a["request"] == b["request"] for a, b in pairs), "Input mismatch")
    check(all(a["output"] == b["output"] for a, b in pairs), "Output mismatch")
    # A peer in the same burst can get a long prefix from the first slot,
    # even in a cold process. Disk reuse must cover the first request too.
    check(min(row["cached"] for row in cold["rows"]) == 0, "Cold cache was not empty")
    check(restored, "No disk load reported by the second process")
    check(all(r["cached"] > 4096 and r["prompt"] <= 512 for r in warm["rows"]),
          "Second process recomputed the prompt")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--slots", type=int, choices=run.SLOTS, default=2)
    p.add_argument("--original", action="store_true")
    p.add_argument("--out", required=True, type=Path, help="new directory for log and report files")
    p.add_argument("--server", type=Path)
    args = p.parse_args()
    check_idle()
    args.out.mkdir(parents=True, exist_ok=False)
    output = args.out / "run.json"
    data = dict(version=run.version(), slots=args.slots, target="original" if args.original else "spellbreak",
                processes=[], complete=False)
    try:
        with TemporaryDirectory(prefix="prompt-test-",dir=args.out) as folder:
            for step in range(2):
                check_idle()
                with socket.socket() as sock:
                    sock.bind((run.HOST,0))
                    port = sock.getsockname()[1]
                cmd, env = run.command(port, server=args.server, slots=args.slots, spellbreak=not args.original,
                                       disk_cache=Path(folder), context=131072)
                run.validate_files(cmd, full=True)
                run.validate_parallel(cmd)
                binary = Path(cmd[0])
                files = binary_id(binary)
                if step:
                    check(files == data["files"], "Runtime changed")
                data.update(files=files, runtime=run.runtime_version(binary))
                log = args.out / ("warm.log" if step else "cold.log")
                info = dict(profile="b390", slots=args.slots)
                data["processes"].append(info)
                with service(cmd, env, log, info) as (_, base):
                    info["batch"] = burst(base, "long", step)
                text = log.read_text(encoding="utf8",errors="replace")
                info["loads"] = sum("loaded prompt with" in line and "from disk" in line
                                    for line in text.splitlines())
                info["cache_bytes"] = sum(f.stat().st_size for f in Path(folder).rglob("*") if f.is_file())
                print("warm" if step else "cold", info["batch"]["wall_s"], "s, disk loads", info["loads"],
                      "cached", [r["cached"] for r in info["batch"]["rows"]], flush=True)
            cold, warm = data["processes"]
            check(cold["cache_bytes"] > 0, "No cache files written by the first process")
            validate(cold["batch"], warm["batch"], warm["loads"])
        data["complete"] = True
    finally:
        output.write_text(json.dumps(data, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()

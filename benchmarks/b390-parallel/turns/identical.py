"""Check repeated prompts, changed tails and identical input with a new output budget."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import socket
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from launcher import run
from scripts import resident
from scripts.compare import binary_id, check, check_idle, save_report, service
from scripts.probe_slots import post


def schedule():
    yield "seed", 1
    for _ in range(8):
        yield "same", 1
    for _ in range(3):
        yield "long", 64
        yield "return", 1
    yield "edit", 1
    yield "edited", 1
    yield "back", 1
    yield "last", 1


def verify(d):
    n = d["slots"]
    check(d["complete"] and n in (2, 4) and d["ctx"]*n == 131072 and d["min_free_mib"] >= 256, "Configuration")
    check(d["length"] in (512, 4096, 8192, 16384) and n*d["length"] <= 32768, "Bad test length")
    check(type(d["enabled"]) is bool and d["change"] in (None, 0, n-1), "Invalid settings")
    start, changed, full, eligible = {}, {}, {}, {}
    seen = set()
    for (step, amount), b in zip(schedule(), d["cases"], strict=True):
        check(b["step"] == step and 0 < b["ms"] and math.isfinite(b["ms"]), "Invalid phase")
        check(sorted(r["slot"] for r in b["rows"]) == list(range(n)), "Missing slot")
        for i, r in enumerate(b["rows"]):
            resident.validate_row(r, amount > 1)
            check(r["task"] not in seen and r["n"] == amount, "Lost task")
            seen.add(r["task"])
            total = d["length"] + 11*i
            check(r["prompt"] > 0 and r["prompt"]+r["cached"] == total, "Wrong number of tokens")
            if step == "seed":
                check(not r["cached"], "Unexpected warm start")
                start[i] = r["input"]
            edit = step in ("edit", "edited") and i == n-1
            if edit:
                check(r["input"] != start[i] and r["input"] == changed.setdefault(i, r["input"]),
                      "Expected one changed input")
            else:
                check(r["input"] == start[i], "History changed")
            if step in ("edit", "back") and i == n-1:
                check(r["cached"] <= total-7, "Reused a changed position")
            if full.get(r["slot"]) == r["input"]:
                eligible[r["task"]] = (r["slot"], step)
            full[r["slot"]] = r["input"] if amount == 1 else None
    check(len(set(start.values())) == n, "Duplicate source")
    hits = d["hits"]
    # The unguarded prototype tried both profiles. In the final candidate
    # the four-slot run is a negative control, even when not forced off.
    dual_only = d["runtime"] == "1.1.0-rc.6"
    expect = d["enabled"] and (not dual_only or n == 2)
    check(expect == bool(hits) and len({t for _, t in hits}) == len(hits), "Unexpected replay count")
    counts = Counter()
    for slot, task in hits:
        check(task in eligible and eligible[task][0] == slot, "Not an exact repeat")
        counts[eligible[task][1]] += 1
    return dict(counts)


def markers(log, data):
    launch = re.findall(r"id +(\d+) \| task (\d+) \| processing task,", log)
    replay = re.findall(r"id +(\d+) \| task (\d+) \| B390 queued replay", log)
    n = data["slots"]
    check(len(launch) == len(data["cases"])*n and len(replay) == log.count("B390 queued replay"), "Incomplete log")
    for j, b in enumerate(data["cases"]):
        ids = {int(s): int(t) for s, t in launch[n*j:n*(j+1)]}
        for r in b["rows"]:
            r["task"] = ids[r["slot"]]
    data["hits"] = [list(map(int, x)) for x in replay]
    data["saves"] = log.count("saving prompt with length")
    data["restores"] = log.count("prompt cache restore took")


def measure(a):
    check_idle()
    check(a.change in (None, 0, a.slots-1) and a.length*a.slots <= 32768, "Invalid neighbor probe")
    with socket.socket() as sock:
        sock.bind((run.HOST, 0))
        port = sock.getsockname()[1]
    cmd, env = run.command(port=port, server=a.server, slots=a.slots, context=131072, spellbreak=True, trace=True)
    run.validate_files(cmd, full=True)
    run.validate_parallel(cmd)
    build = run.runtime_version(cmd[0])
    if build == "1.1.0-rc.5-repeat-l":
        if not a.off:
            env["CODER_B390_TRY_SAME"] = "1"
    elif a.off:
        env["CODER_B390_NO_QUEUE_REPLAY"] = "1"
    data = dict(profile="b390", runtime=build, files=binary_id(Path(cmd[0])), slots=a.slots, target="spellbreak",
                enabled=not a.off, change=a.change, length=a.length, complete=False, cases=[], gpu_process={})
    a.out.mkdir(parents=True, exist_ok=False)
    log = a.out/"server.log"

    def save():
        save_report(a.out/"run.json", data, indent=1)

    try:
        with service(cmd, env, log, data) as (_, base):
            histories = [resident.history(base, a.length, i) for i in range(a.slots)]
            if a.change is not None:
                seq = histories[a.change]
                seq[64:256] = reversed(seq[64:256])
            alternate = [h[:] for h in histories]
            alternate[-1][-7] = 96 if histories[-1][-7] == 97 else 97
            for phase, amount in schedule():
                hs = alternate if phase in ("edit", "edited") else histories
                q = resident.request(-1, hs, amount)
                del q["id_slot"]
                start = time.perf_counter()
                replies = post(base, "/completion", q)
                ms = round(1000*(time.perf_counter()-start), 3)
                replies.sort(key=lambda r: r["index"])
                check([r["index"] for r in replies] == list(range(a.slots)), "Missing reply")
                rows = [resident.result(resident.request(r["id_slot"], h, amount), r)
                        for h, r in zip(hs, replies, strict=True)]
                data["cases"].append(dict(step=phase, rows=rows, ms=ms))
                save()
                print(phase, ms, [r["prompt"] for r in rows], flush=True)
        markers(log.read_text(encoding="utf8", errors="replace"), data)
        data["counts"] = verify(dict(data, complete=True))
        data["complete"] = True
        print("verified", a.slots, data["counts"], data["saves"], data["restores"])
    finally:
        save()


def compare(a, b):
    check(a["files"] == b["files"] and a["slots"] == b["slots"] and a["length"] == b["length"], "Wrong control")
    check(a["change"] is None and (a["enabled"] == b["enabled"] if b["change"] is not None else
                                    not a["enabled"] and b["enabled"]), "Wrong switch or changed prompt")
    for d in (a, b):
        check(verify(d) == d["counts"], "Inconsistent log summary")
    phases = {}
    for x, y in zip(a["cases"], b["cases"], strict=True):
        label = x["step"]
        value = phases.setdefault(label, [0, 0, 0, 0, 0, 0, 0, 0])
        value[0] += x["ms"]
        value[1] += y["ms"]
        value[2] += int(y["ms"] < x["ms"])
        for i, (r, s) in enumerate(zip(x["rows"], y["rows"], strict=True)):
            check((r["input"] != s["input"]) == (b["change"] == i), "Input mismatch")
            if i == b["change"]:
                continue
            value[3] += 1
            value[4] += int(r["slot"] == s["slot"])
            value[5] += int(r["cached"] == s["cached"])
            value[6] += int(r["output"] == s["output"])
            value[7] += int("top" in r and r["top"] == s["top"])
    for v in phases.values():
        v[:2] = [round(t, 3) for t in v[:2]]
    return phases


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--out", type=Path)
    g.add_argument("--compare", nargs=2, type=Path)
    p.add_argument("--server", type=Path)
    p.add_argument("--off", action="store_true")
    p.add_argument("--change", type=int)
    p.add_argument("--slots", type=int, choices=(2, 4), default=2)
    p.add_argument("--length", type=int, choices=(512, 4096, 8192, 16384), default=4096)
    args = p.parse_args()
    if args.compare:
        print(json.dumps(compare(*(json.loads(f.read_bytes()) for f in args.compare)), indent=2))
    else:
        measure(args)

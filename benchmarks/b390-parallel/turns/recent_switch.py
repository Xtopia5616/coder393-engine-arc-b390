"""Measure a single client, then alternate full and partial warm batches."""
import argparse
import json
import math
from pathlib import Path
import re
import socket
from statistics import median
import sys
import time

ROOT = next(p for p in Path(__file__).resolve().parents if (p/"scripts/resident.py").is_file())
sys.path.insert(0, str(ROOT))
from launcher import run
from scripts import resident
from scripts.compare import binary_id, check, check_idle, save_report, service
from scripts.probe_slots import post


def plan(slots):
    yield "init", 1
    for _ in range(8):
        yield "solo", 1
    for _ in range(10):
        yield "all", slots
        # One client keeps working after a batch, then repeats a second time.
        yield "leave", 1
        yield "again", 1


def markers(text, cases):
    starts = list(re.finditer(r"id +(\d+) \| task (\d+) \| processing task,", text))
    waits = list(re.finditer(r"B390 arrival wait=(\d+) ready=([01])", text))
    check(len(waits) == text.count("B390 arrival wait="), "Partial arrival log")
    cursor = j = 0
    for b in cases:
        end = cursor + len(b["rows"])
        ids = {int(m[1]): int(m[2]) for m in starts[cursor:end]}
        check(len(ids) == end-cursor, "Duplicate or missing start")
        for r in b["rows"]:
            r["task"] = ids[r["slot"]]
        b["waits"] = []
        stop = starts[end].start() if end < len(starts) else len(text)
        while j < len(waits) and waits[j].start() < stop:
            check(waits[j].start() > starts[cursor].start(), "Wait before admission")
            b["waits"].append([int(waits[j][1]), int(waits[j][2])])
            j += 1
        cursor = end
    check(cursor == len(starts) and j == len(waits), "Unexpected server events")


def verify(d):
    n = d["slots"]
    check(d["complete"] and n in (2,4) and d["ctx"]*n == 131072, "Bad configuration")
    check(d["min_free_mib"] >= 256 and d["arrival_us"] in (0, 500, 1000, 1500, 2000, 3000, 4000, 20000), "Invalid options")
    history = [0]*n
    affinity = 0
    ids = set()
    times, stalls = {}, {}
    for (mode, size), b in zip(plan(n), d["cases"], strict=True):
        check(mode == b["mode"] and len(b["rows"]) == size, "Invalid schedule")
        check(math.isfinite(b["ms"]) and b["ms"] > 0, "Invalid wall time")
        times.setdefault(mode, []).append(b["ms"])
        stalls.setdefault(mode, [])
        if mode != "leave" or not d["arrival_us"]:
            check(not b["waits"], f"Unexpected delay in {mode}")
        else:
            check(b["waits"] and all(us >= 0 and ready in (0, 1) for us, ready in b["waits"]), "Missing wait")
            stalls[mode].append(sum(us for us, _ in b["waits"]))
        if mode == "all":
            check(sorted(r["slot"] for r in b["rows"]) == list(range(n)), "Duplicate slot")
            affinity = b["rows"][0]["slot"]
        else:
            check(b["rows"][0]["slot"] == affinity, "Lost affinity")
        for i,r in enumerate(b["rows"]):
            resident.validate_row(r, False)
            check(r["task"] not in ids, "Repeated task")
            ids.add(r["task"])
            width = 8 if history[i] else 512 + 11*i
            check(r["cached"] == history[i] and r["prompt"] == width, f"Lost history in {mode}")
            history[i] += width
    return {k: dict(median=round(median(v), 3), seconds=round(sum(v)/1000, 3),
                    events=len(stalls[k]), delay_us=round(median(stalls[k] or [0]), 2),
                    max_us=max(stalls[k], default=0)) for k,v in times.items()}


def exercise(base, d, save):
    n = d["slots"]
    histories = [resident.history(base, 1024, i) for i in range(n)]
    lengths = [0]*n
    affinity = 0
    for mode, size in plan(n):
        for i in range(size):
            lengths[i] = lengths[i]+8 if lengths[i] else 512 + 11*i
        seqs = [histories[i][:lengths[i]] for i in range(size)]
        if size == 1:
            q = resident.request(affinity, seqs[0], 1)
        else:
            q = resident.request(-1, seqs, 1)
            del q["id_slot"]
        start = time.perf_counter()
        answers = post(base, "/completion", q)
        elapsed = round(1000*(time.perf_counter()-start), 3)
        if size > 1:
            answers = sorted(answers, key=lambda a: a["index"])
            check([a["index"] for a in answers] == list(range(n)), "Bad indices")
        else:
            answers = [answers]
        rows = [resident.result(resident.request(a["id_slot"], seqs[i], 1), a) for i, a in enumerate(answers)]
        affinity = rows[0]["slot"]
        d["cases"].append(dict(mode=mode, rows=rows, ms=elapsed))
        print(mode, elapsed, [(r["slot"],r["cached"]) for r in rows], flush=True)
        save()


def main(a):
    check_idle()
    with socket.socket() as sock:
        sock.bind((run.HOST, 0))
        port = sock.getsockname()[1]
    cmd, env = run.command(port=port, slots=a.slots, server=a.server, context=131072, spellbreak=True)
    if a.arrival_us:
        env["CODER_B390_ARRIVAL_US"] = str(a.arrival_us)
    else:
        env["CODER_B390_NO_ARRIVAL_WINDOW"] = "1"
    env["CODER_V3_TRACE"] = "1"
    run.validate_files(cmd, full=True)
    run.validate_parallel(cmd)
    a.out.mkdir(parents=True, exist_ok=False)
    d = dict(profile="b390", runtime=run.runtime_version(cmd[0]), files=binary_id(Path(cmd[0])),
             slots=a.slots, target="spellbreak", arrival_us=a.arrival_us, complete=False, cases=[], gpu_process={})

    def save():
        save_report(a.out/"run.json", d, indent=1)

    log = a.out/"server.log"
    try:
        with service(cmd, env, log, d) as (_, base):
            exercise(base, d, save)
        markers(log.read_text(encoding="utf8", errors="replace"), d["cases"])
        d["summary"] = verify(dict(d, complete=True))
        d["complete"] = True
        print("verified", a.slots, d["summary"])
    finally:
        save()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--slots", type=int, choices=(2, 4), default=2)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--server", type=Path)
    p.add_argument("--arrival-us", type=int, choices=(0,500,1000,1500,2000,3000,4000,20000), default=0)
    main(p.parse_args())

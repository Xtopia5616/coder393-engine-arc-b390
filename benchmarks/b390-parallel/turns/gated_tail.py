"""Replay short and long output limits. Never append sampled tokens to later inputs."""
import argparse
from collections import Counter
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
from scripts.probe_slots import post, together

SHORT = (3, 4, 5, 6, 7, 8, 9, 13, 15, 16, 17)
LONG = (32, 47, 64, 83)


def schedule(n, mode, rounds):
    yield -2, "initial", [1]*n
    if mode == "mixed":
        for i in range(8):
            yield i, "forced", [1+(i+3*j) % 8 for j in range(n)]
        for i in range(8):
            yield i, "normal", [1+(i+5*j) % 11 if j != (i % n) else 24+i for j in range(n)]
        return
    yield -1, "warm", [12]*n
    for i in range(rounds):
        sizes = LONG if mode == "long" else SHORT
        for budget in sizes if not i % 2 else reversed(sizes):
            yield i, mode, [budget]*n


def dispatch(text):
    pattern = r"id +(\d+) \| task (\d+) \| B390 draft tail proposed=(\d+) keep=(\d+) left=(\d+)"
    entries = [[int(x) for x in line] for line in re.findall(pattern, text)]
    check(len(entries) == text.count("B390 draft tail "), "Unparsed tail")
    return entries


def tasks(log, slots):
    by_slot = [[] for _ in range(slots)]
    pattern = r"id +(\d+) \| task (\d+) \| processing task,"
    for slot, task in re.findall(pattern, log):
        by_slot[int(slot)].append(int(task))
    return [list(row) for row in zip(*by_slot, strict=True)]


def check_tasks(data):
    owners = {}
    previous = -1
    for item, line in zip(data["cases"], data["tasks"], strict=True):
        check(len(line) == data["slots"] and min(line) > previous, "Unexpected launch order")
        previous = max(line)
        # The server log is indexed by physical slot, whereas an array
        # response is indexed by input. A restored prompt may switch slots.
        rows = item["rows"]
        check(all(type(r["slot"]) is int for r in rows) and
              sorted(r["slot"] for r in rows) == list(range(data["slots"])), "Missing or duplicate slot")
        if data["mode"] != "mixed":
            check([line[r["slot"]] for r in rows] == sorted(line), "Task does not match array index")
        for r in rows:
            slot = r["slot"]
            task = line[slot]
            check(task not in owners, "Duplicate task")
            owners[task] = (slot, item["group"], r["n"])
    for slot, task, count, keep, left in data["tails"]:
        index, group, budget = owners[task]
        check(slot == index and budget >= 6 and left < budget and group != "forced", "Unexpected draft padding")
    return owners


def verify(d):
    check_tasks(d)
    slots, threshold = d["slots"], d["threshold"]
    check(d["complete"] and slots in (2, 4) and d["ctx"]*slots == 131072, "Bad configuration")
    check(d["min_free_mib"] >= 256 and d["length"] in (512, 4096), "Bad free RAM or history")
    check(d["mode"] in ("short", "long", "mixed") and threshold in (0, 2, 3, 4, 5), "Bad mode")
    ids = d["forced_ids"]
    check(len(set(ids)) == len(ids) == slots, "Bad control tokens")
    inputs, outputs = {}, {}
    accepted = proposed = 0
    times = []
    order = schedule(slots, d["mode"], d["rounds"])
    for b, (turn, group, limits) in zip(d["cases"], order, strict=True):
        check((b["turn"], b["group"]) == (turn, group), "Bad order")
        check(math.isfinite(b["ms"]) and b["ms"] > 0, "Bad measurement")
        if turn >= 0:
            times.append(b["ms"])
        for i, (r, amount) in enumerate(zip(b["rows"], limits, strict=True)):
            if d["mode"] == "mixed":
                check(r["slot"] == i, "Pinned client switched slots")
            check(r["n"] == amount, "Wrong number of returned tokens")
            check(r["cached"]+r["prompt"] == d["length"]+11*i and r["prompt"] >= 1, "Wrong input length")
            check(0 <= r["accepted"] <= r["proposed"] and r["accepted"] < amount, "Bad acceptance")
            check(r["input"] == inputs.setdefault(i, r["input"]), "Generated content fed back")
            check(all(re.fullmatch("[0-9a-f]{64}", r[k]) for k in ("input","output")), "Bad digest")
            if group == "forced":
                check(r["output"] == resident.fingerprint([ids[i]]*amount), "Peer changed forced sequence")
            if turn >= 0:
                outputs[turn, group, i, amount] = r["output"]
                accepted += r["accepted"]
                proposed += r["proposed"]
    check(len(set(inputs.values())) == slots, "Repeated histories")
    tails = d["tails"]
    check(bool(tails) == bool(threshold), "Missing or unexpected final draft")
    for i, task, count, keep, left in tails:
        check(0 <= i < slots and task >= 0 and threshold <= left <= 6, "Unexpected tail")
        check(0 <= count <= 6 and keep == min(count, left-1), "Bad candidate truncation")
    return inputs, outputs, times, dict(accepted=accepted, proposed=proposed, tails=len(tails),
        clipped=sum(count-keep for _,_,count,keep,_ in tails), left=dict(Counter(r[-1] for r in tails)))


def compare(trials):
    base, ranking, reports = None, None, []
    for d in trials:
        inputs, outputs, times, stats = verify(d)
        if base is None:
            base, ranking = inputs, outputs
        check(d["mode"] == trials[0]["mode"] and inputs == base and outputs.keys() == ranking.keys(),
              "Mismatched schedules")
        reports.append(dict(slots=d["slots"], length=d["length"], mode=d["mode"], threshold=d["threshold"],
                            rows=len(outputs), same=sum(v == ranking[k] for k,v in outputs.items()),
                            total_s=round(sum(times)/1000, 3), median_ms=round(median(times), 2), **stats))
    return reports


def experiment(a, base, data, save):
    n = a.slots
    inputs = [resident.history(base, a.length, i) for i in range(n)]
    for char in "ZqRt"[:n]:
        token, = post(base, "/tokenize", dict(content=char, add_special=False))["tokens"]
        data["forced_ids"].append(token)
    for turn, group, limits in schedule(n, a.mode, a.rounds):
        qs = [resident.request(i, prompt, amount) for i, (prompt, amount) in enumerate(zip(inputs, limits, strict=True))]
        if group == "forced":
            for i, q in enumerate(qs):
                q["logit_bias"] = [[data["forced_ids"][i], 250.0]]
        if a.mode == "mixed":
            start = time.perf_counter()
            replies = together(base, qs)
        else:
            q = resident.request(-1, inputs, limits[0])
            del q["id_slot"]
            start = time.perf_counter()
            replies = post(base, "/completion", q)
            replies = sorted(replies, key=lambda r:r["index"])
            check([r["index"] for r in replies] == list(range(n)), "Missing arrays")
        elapsed = round(1000*(time.perf_counter()-start), 3)
        if a.mode != "mixed":
            check(sorted(r["id_slot"] for r in replies) == list(range(n)), "Missing or duplicate slot")
            for q, r in zip(qs, replies, strict=True):
                q["id_slot"] = r["id_slot"]
        rows = [resident.result(q,r) for q,r in zip(qs,replies,strict=True)]
        if group == "forced":
            for i, r in enumerate(rows):
                check(r["output"] == resident.fingerprint([data["forced_ids"][i]]*limits[i]), "Wrong forced ID")
        data["cases"].append(dict(turn=turn, group=group, ms=elapsed, rows=rows))
        print(turn, group, limits, round(elapsed), [r["prompt"] for r in rows], flush=True)
        save()


def execute(a):
    check_idle()
    with socket.socket() as sock:
        sock.bind((run.HOST, 0))
        port = sock.getsockname()[1]
    cmd, env = run.command(port=port, slots=a.slots, server=a.server, context=131072, spellbreak=True)
    env["CODER_V3_TRACE"] = "1"
    env["CODER_B390_NO_QUEUE_REUSE"] = "1"
    if a.threshold:
        env["CODER_B390_TRY_DRAFT_TAIL"] = str(a.threshold)
    if a.mode != "mixed":
        cmd.append("--no-cache-idle-slots")
    run.validate_files(cmd, full=True)
    run.validate_parallel(cmd)
    a.out.mkdir(parents=True, exist_ok=False)
    d = dict(profile="b390", runtime=run.runtime_version(cmd[0]), files=binary_id(Path(cmd[0])),
             slots=a.slots, target="spellbreak", mode=a.mode, rounds=a.rounds, length=a.length,
             threshold=a.threshold, forced_ids=[], complete=False, cases=[])
    if a.gpu_memory:
        d["gpu_process"] = {}

    def save():
        save_report(a.out/"run.json", d, indent=1)

    save()
    try:
        with service(cmd, env, a.out/"server.log", d) as (_, base):
            experiment(a, base, d, save)
        log = (a.out/"server.log").read_text(encoding="utf8", errors="replace")
        d["tails"] = dispatch(log)
        d["tasks"] = tasks(log, a.slots)
        print(compare([dict(d, complete=True)]))
        d["complete"] = True
    finally:
        save()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path)
    action.add_argument("--compare", type=Path, nargs="+")
    p.add_argument("--server", type=Path)
    p.add_argument("--gpu-memory", action="store_true")
    p.add_argument("--mode", choices=("short","long","mixed"), default="short")
    p.add_argument("--length", type=int, choices=(512,4096), default=512)
    p.add_argument("--rounds", type=int, choices=range(1,9), default=2)
    p.add_argument("--threshold", type=int, choices=(0,2,3,4,5), default=0)
    p.add_argument("--slots", type=int, choices=(2,4), default=2)
    args = p.parse_args()
    if args.compare:
        print(json.dumps(compare([json.loads(p.read_bytes()) for p in args.compare]), indent=2))
    else:
        execute(args)

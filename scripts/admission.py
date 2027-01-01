"""Exercise a mixed queue drain, idle restore, edit, replay and a fresh request."""
import argparse
import json
from pathlib import Path
import socket
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from launcher import run
from scripts import batch_probe, resident
from scripts.compare import add_batch_options, batch_options, binary_id, check, check_idle, save_report, service
from scripts.probe_slots import post

STEPS = ("seed", "all", "partial", "return", "edit", "replay", "fresh", "again")


def verify(d):
    n = d["slots"]
    check(d["complete"] and n in (2, 4) and d["min_free_mib"] >= 256 and d["ctx"]*n == 131072, "Bad settings")
    changed = d.get("change_slot")
    check(changed is None or type(changed) is int and 0 <= changed < n, "Invalid source history")
    check(type(d.get("keep_idle", False)) is bool, "Invalid idle policy")
    old = [0]*n
    last = [None]*n
    check([s["step"] for s in d["cases"]] == list(STEPS), "Missing step")
    for case in d["cases"]:
        step, rows = case["step"], case["rows"]
        check(len(rows) == (1 if step == "fresh" else n-1 if step == "partial" else n), "Missing row")
        check(len({r["slot"] for r in rows}) == len(rows), "Duplicate slot")
        for i, r in enumerate(rows):
            idx = n-1 if step == "fresh" else i
            resident.validate_row(r, False)
            total = r["cached"] + r["prompt"]
            check(0 <= r["slot"] < n and r["prompt"] > 0, "Invalid slot or input")
            if step == "seed":
                check(total == 512+11*idx and not r["cached"], "Wrong initial input")
            elif step == "fresh":
                check(total == old[idx] and not r["cached"], "Ignored cache_prompt=false")
            elif step == "replay":
                check(total == old[idx] and 0 < r["cached"] < total, "No replay hit")
            elif step == "edit" and idx == n-1:
                check(total == old[idx]+3 and r["cached"] <= old[idx]-7, "Reused changed suffix")
            else:
                check(total == old[idx]+3 and r["cached"] == old[idx], "Dropped an unchanged prefix")
            check((last[idx] == r["input"]) == (step in ("fresh", "replay")), "Wrong history")
            old[idx], last[idx] = total, r["input"]
    trace = d["cache"]
    check(all(type(trace[k]) is int and trace[k] >= 0 for k in ("saves", "restores", "retained")), "Bad totals")
    if d.get("keep_idle"):
        check(not any(trace[k] for k in ("saves", "restores", "retained")), "Idle history was saved")
        return trace
    check(trace["saves"] > 0 and trace["restores"] > 0, "Idle peer did not make the round trip")
    if d["no_queue_reuse"]:
        check(trace["retained"] == 0, "Unexpected queued prefix reuse")
    else:
        check(trace["retained"] >= n-1, "No queued continuation")
    return trace


def histories(base, n, changed=None):
    check(changed is None or type(changed) is int and 0 <= changed < n, "Invalid source history")
    hs = [resident.history(base, 512, i) for i in range(n)]
    if changed is not None:
        # Keep both ends intact so the same edit, replay and cache suffix
        # still apply. Vary token values, never the input size or schedule.
        row = hs[changed]
        before = row[96:352]
        row[96:352] = reversed(before)
        check(row[96:352] != before, "History did not change")
    return hs


def run_cases(base, n, changed=None):
    hs = histories(base, n, changed)
    extra = list(batch_probe.suffixes(base, n, "counter"))
    last = [None]*n
    for turn, step in enumerate(STEPS):
        ids = [n-1] if step == "fresh" else list(range(n-1 if step == "partial" else n))
        if step == "edit":
            hs[-1][-7] = 97 if hs[-1][-7] != 97 else 96
        if step not in ("seed", "replay", "fresh"):
            for i in ids:
                hs[i].extend(extra[i][turn*3:turn*3+3])
        if len(ids) > 1:
            _, rows = batch_probe.sample(base, [hs[i] for i in ids])
        else:
            i, = ids
            q = resident.request(last[i], hs[i], 1)
            q["cache_prompt"] = step != "fresh"
            rows = [resident.result(q, post(base, "/completion", q))]
        for i, row in zip(ids, rows, strict=True):
            last[i] = row["slot"]
        print(step, [(r["slot"], r["prompt"], r["cached"]) for r in rows], flush=True)
        yield dict(step=step, rows=rows)


def execute(a):
    check(a.change_slot is None or 0 <= a.change_slot < a.slots, "Invalid source history")
    check_idle()
    with socket.socket() as sock:
        sock.bind((run.HOST, 0))
        port = sock.getsockname()[1]
    cmd, env = run.command(port=port, server=a.server, slots=a.slots, context=131072, spellbreak=True)
    flags = batch_options(env, a)
    if a.keep_idle:
        cmd.append("--no-cache-idle-slots")
    run.validate_files(cmd, full=True)
    run.validate_parallel(cmd)
    d = dict(profile="b390", runtime=run.runtime_version(cmd[0]), files=binary_id(Path(cmd[0])),
             slots=a.slots, target="spellbreak", keep_idle=a.keep_idle, change_slot=a.change_slot,
             **flags, complete=False, cases=[])
    if a.gpu_memory:
        d["gpu_process"] = {}
    a.out.mkdir(parents=True, exist_ok=False)
    try:
        with service(cmd, env, a.out/"server.log", d) as (_, base):
            for case in run_cases(base, a.slots, a.change_slot):
                d["cases"].append(case)
        text = (a.out/"server.log").read_text(encoding="utf8", errors="replace")
        d["cache"] = dict(saves=text.count("saving prompt with length"),
                          restores=text.count("prompt cache restore took"),
                          retained=text.count("B390 queued continuation"))
        print(verify(dict(d, complete=True)))
        d["complete"] = True
    finally:
        save_report(a.out/"run.json", d, indent=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slots", type=int, choices=(2, 4), default=2)
    parser.add_argument("--gpu-memory", action="store_true")
    add_batch_options(parser)
    parser.add_argument("--change-slot", type=int, help="reverse part of one logical input, indexed from 0")
    parser.add_argument("--keep-idle", action="store_true", help="retain idle histories without RAM round trips")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--server", type=Path)
    execute(parser.parse_args())

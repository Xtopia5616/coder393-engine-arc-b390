"""Cross-check parallel tail budgets against sampler and reply constraints."""
import argparse
import json
import math
from pathlib import Path
import re
import socket
import sys
import time

ROOT = next(p for p in Path(__file__).resolve().parents if (p/"scripts/resident.py").is_file())
sys.path.insert(0, str(ROOT))
from launcher import run
from scripts import resident
from scripts.compare import binary_id, check, check_idle, save_report, service
from scripts.probe_slots import post, together

# Same prefix before every request. Do not rely on stable free generation.
STEPS = ("initial", "tiny", "bias", "grammar", "rank", "sample", "greedy", "mixed")
LIMITS = (1, 5, 7, 7, 7, 7, 7, 7)


def kind(name, i):
    return ("greedy", "rank", "sample", "bias")[i] if name == "mixed" else name


def markers(log, data):
    launch = re.findall(r"id +(\d+) \| task (\d+) \| processing task,", log)
    tags = re.findall(r"id +(\d+) \| task (\d+) \| B390 draft tail proposed=(\d+) keep=(\d+) left=(\d+)", log)
    check(len(tags) == log.count("B390 draft tail "), "Bad draft marker")
    n = data["slots"]
    check(len(launch) == n * len(STEPS), "Unexpected task count")
    for j, b in enumerate(data["cases"]):
        ids = {int(s): int(t) for s, t in launch[n*j:n*(j+1)]}
        for r in b["rows"]:
            r["task"] = ids[r["slot"]]
    data["tails"] = [list(map(int, row)) for row in tags]


def verify(d):
    n = d["slots"]
    check(d["complete"] and n in (2, 4) and d["ctx"]*n == 131072, "Invalid context")
    check(d["min_free_mib"] >= 256 and d["threshold"] in (0, 2, 3), "Invalid options")
    check(len(set(d["ids"])) == n, "Need distinct control tokens")
    inputs, owners = {}, {}
    for b, step, limit in zip(d["cases"], STEPS, LIMITS, strict=True):
        check(b["step"] == step and math.isfinite(b["ms"]) and b["ms"] > 0, "Bad schedule")
        check(len(b["rows"]) == n, "Wrong batch size")
        for i, r in enumerate(b["rows"]):
            if step == "initial":
                resident.validate_row(r, False)
            else:
                validate_reply(r)
            mode = kind(step, i)
            check(r["slot"] == i and r["task"] not in owners, "Lost task or slot")
            owners[r["task"]] = (i, step, mode, limit)
            check(r["input"] == inputs.setdefault(i, r["input"]), "Changed input")
            check(r["prompt"] > 0 and r["prompt"]+r["cached"] == 512+11*i, "Invalid prompt length")
            check(r["n"] == limit and r["accepted"] < limit, "Exceeded token limit")
            if mode in ("grammar", "bias"):
                check(r["output"] == resident.fingerprint([d["ids"][i]]*limit), "Changed forced answer")
            if mode == "rank":
                check(r["ranked"] == limit, "Missing probability rows")
    check(len(set(inputs.values())) == n, "Repeated initial history")
    counts = {k: 0 for k in STEPS}
    last = {}
    for slot, task, proposed, keep, left in d["tails"]:
        i, step, mode, limit = owners[task]
        check(d["threshold"] and i == slot and mode == "greedy", "Unexpected draft padding")
        check(d["threshold"] <= left <= 6 and left < last.get(task, limit), "Invalid remaining budget")
        check(0 <= proposed <= 6 and keep == min(proposed, left-1), "Did not truncate")
        last[task] = left
        counts[step] += 1
    check(bool(d["threshold"]) == bool(counts["greedy"]), "Missing positive control")
    return counts


def validate_reply(r):
    check(all(re.fullmatch("[a-f0-9]{64}", r[k]) for k in ("input", "output")), "Invalid digest")
    check(0 <= r["accepted"] <= r["proposed"] and r["cached"] >= 0, "Invalid count")
    check(all(math.isfinite(r[k]) and r[k] >= 0 for k in ("pp", "decode")), "Bad time")


def exercise(base, d, save):
    n = d["slots"]
    inputs = [resident.history(base, 512, i) for i in range(n)]
    chars = "ZqRt"[:n]
    for ch in chars:
        token, = post(base, "/tokenize", dict(content=ch, add_special=False))["tokens"]
        d["ids"].append(token)
    for step, limit in zip(STEPS, LIMITS, strict=True):
        qs = []
        for i, prompt in enumerate(inputs):
            q = resident.request(i, prompt, limit)
            mode = kind(step, i)
            if mode == "bias":
                q["logit_bias"] = [[d["ids"][i], 250.0]]
            elif mode == "grammar":
                # A grammar must allow EOG. Require exactly this many token IDs
                # so the grammar itself excludes early completion and BPE merges.
                q["ignore_eos"] = False
                q["grammar"] = "root ::= " + " ".join([f"<[{d['ids'][i]}]>"] * limit)
            elif mode == "rank":
                q["n_probs"] = 4
            elif mode == "sample":
                q["temperature"] = 0.6
            qs.append(q)
        started = time.perf_counter()
        replies = together(base, qs)
        ms = round(1000*(time.perf_counter() - started), 3)
        rows = []
        for i, (q, a) in enumerate(zip(qs, replies, strict=True)):
            r = resident.result(q, a)
            if kind(step, i) == "rank":
                ranks = a["completion_probabilities"]
                r["ranked"] = len(ranks)
                check([x["id"] for x in ranks] == a["tokens"] and
                      all(len(x["top_logprobs"]) == 4 for x in ranks), "Unaligned ranks")
            rows.append(r)
        d["cases"].append(dict(step=step, rows=rows, ms=ms))
        print(step, ms, [r["n"] for r in rows], flush=True)
        save()


def main(a):
    check_idle()
    with socket.socket() as sock:
        sock.bind((run.HOST, 0))
        port = sock.getsockname()[1]
    cmd, env = run.command(port=port, slots=a.slots, server=a.server, context=131072, spellbreak=True)
    env["CODER_V3_TRACE"] = "1"
    if a.threshold:
        env["CODER_B390_TRY_DRAFT_TAIL"] = str(a.threshold)
    else:
        env["CODER_B390_NO_DRAFT_TAIL"] = "1"
    run.validate_files(cmd, full=True)
    run.validate_parallel(cmd)
    a.out.mkdir(parents=True, exist_ok=False)
    d = dict(profile="b390", runtime=run.runtime_version(cmd[0]), files=binary_id(Path(cmd[0])),
             slots=a.slots, target="spellbreak", threshold=a.threshold, ids=[], complete=False, cases=[], gpu_process={})

    def save():
        save_report(a.out/"run.json", d, indent=1)

    log = a.out/"server.log"
    try:
        with service(cmd, env, log, d) as (_, base):
            exercise(base, d, save)
        markers(log.read_text(encoding="utf8", errors="replace"), d)
        d["counts"] = verify(dict(d, complete=True))
        d["complete"] = True
        print("verified", a.slots, d["counts"])
    finally:
        save()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--slots", type=int, choices=(2, 4), default=2)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--server", type=Path)
    p.add_argument("--threshold", type=int, choices=(0, 2, 3), default=3)
    main(p.parse_args())

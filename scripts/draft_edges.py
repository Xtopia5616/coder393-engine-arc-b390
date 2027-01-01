"""Cross-check parallel tail budgets against sampler and reply constraints."""
import math
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import probe_run
from scripts import resident
from scripts.compare import check
from scripts.probe_slots import post, together

# Same prefix before every request. Do not rely on stable free generation.
STEPS = ("initial", "tiny", "six", "seven", "bias", "grammar", "rank", "sample", "greedy", "mixed")
LIMITS = (1, 5, 6, 7, 16, 16, 16, 16, 16, 16)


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
            owners[r["task"]] = (i, step, mode, limit, r["accepted"])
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
        i, step, mode, limit, accepted = owners[task]
        check(d["threshold"] and i == slot and mode == "greedy", "Unexpected draft padding")
        check(limit >= 8 and accepted > 0 and left <= limit-3, "Padded before accepting any draft")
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


def apply_sampler(q, mode, token):
    if mode == "bias":
        q["logit_bias"] = [[token, 250.0]]
    elif mode == "grammar":
        # A grammar must allow EOG. Require exactly this many token IDs
        # so the grammar itself excludes early completion and BPE merges.
        q["ignore_eos"] = False
        q["grammar"] = "root ::= " + " ".join([f"<[{token}]>"] * q["n_predict"])
    elif mode == "rank":
        q["n_probs"] = 4
    elif mode == "sample":
        q["temperature"] = 0.6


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
            apply_sampler(q, mode, d["ids"][i])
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


def finish(log, data):
    markers(log, data)
    data["counts"] = verify(dict(data, complete=True))
    return data["counts"]


if __name__ == "__main__":
    disable = "no_draft_tail"
    a = probe_run.arguments(__doc__, disable)
    probe_run.measure(a, disable, exercise, finish, trace=True, threshold=0 if a.off else 3, ids=[])

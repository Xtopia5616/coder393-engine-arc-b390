"""Check multi-slot suffix folding around checkpoint and sliding-window limits."""
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import probe_run
from scripts import resident
from scripts.compare import check
from scripts.probe_slots import post

# Step, total length, maximum generation, require folding when enabled.
# The edit can restore a checkpoint or lose part of the cached suffix.
STEPS = (
    ("initial", 511, 1, False), ("below", 516, 1, False), ("four", 520, 1, False),
    ("five", 525, 1, True), ("limit", 549, 1, True), ("extra", 574, 1, False),
    ("alone", 590, 1, False), ("edit", 598, 1, None), ("long", 2024, 1, False),
    ("edge", 2047, 1, True), ("over", 2052, 1, False), ("reset", 768, 1, False),
    ("reply", 784, 64, True),
)


def markers(text, cases):
    starts = re.findall(r"id +(\d+) \| task (\d+) \| processing task,", text)
    hits = re.findall(r"id +(\d+) \| task (\d+) \| B390 short turn suffix=(\d+)", text)
    check(len(hits) == text.count("B390 short turn suffix="), "Unparsed marker")
    signals = {(s, t): int(k) for s, t, k in hits}
    check(len(signals) == len(hits), "Repeated fold")
    cursor = 0
    for case in cases:
        stop = cursor + len(case["rows"])
        ids = {int(s): t for s, t in starts[cursor:stop]}
        check(len(ids) == len(case["rows"]), "Missing launch")
        for r in case["rows"]:
            t = ids[r["slot"]]
            r["task"] = int(t)
            r["folded"] = signals.pop((str(r["slot"]), t), 0)
        cursor = stop
    check(cursor == len(starts) and not signals, "Unexpected task or marker")


def verify(d):
    n = d["slots"]
    check(d["complete"] and n in (2, 4) and d["ctx"]*n == 131072, "Invalid slots or context")
    check(d["min_free_mib"] >= 256 and type(d["off"]) is bool, "Invalid run")
    tasks = set()
    previous = [0]*n
    count = 0
    for case, (name, total, budget, expected) in zip(d["cases"], STEPS, strict=True):
        rows = case["rows"]
        check(case["step"] == name and case["ms"] > 0, "Bad step")
        size = 1 if name == "alone" else n
        check(len(rows) == size == len({r["slot"] for r in rows}), "Bad batch")
        for i, r in enumerate(rows):
            resident.validate_row(r, budget == 64)
            check(0 <= r["slot"] < n and r["task"] not in tasks, "Repeated task")
            tasks.add(r["task"])
            check(r["n"] == budget and r["prompt"] > 0 and r["prompt"] + r["cached"] == total,
                  f"Bad prompt or reply count at {name}")
            if name == "edit" and i == n-1:
                check(r["cached"] <= 567, "Reused edited tokens")
            elif name in ("initial", "reset"):
                check(r["cached"] == 0, "Unexpected hit")
            else:
                check(r["cached"] == previous[i], f"Lost a known prefix at {name} in lane {i}")
            k = r["folded"]
            if d["off"] or expected is False:
                check(k == 0, f"Unexpected fold at {name}")
            elif expected:
                check(k > 0, f"Missing fold at {name} in lane {i}")
            if k:
                check(k == r["prompt"] and 5 <= k <= 24 and r["cached"] >= 512 and total+budget <= 2048,
                      "Folded outside the supported range")
                count += 1
            previous[i] = total
    return count


def exercise(base, d, save):
    n = d["slots"]
    histories = [resident.history(base, 2052-11*i, i) for i in range(n)]
    last = None
    for name, goal, budget, _ in STEPS:
        if name == "edit":
            old = histories[-1][567]
            histories[-1][567] = 55 if old != 55 else 56
        single = name == "alone"
        inputs = [h[:goal] for h in histories]
        q = resident.request(last if single else -1, inputs[0] if single else inputs, budget)
        if not single:
            del q["id_slot"]
        if name == "reset":
            q["cache_prompt"] = False
        start = time.perf_counter()
        answers = post(base, "/completion", q)
        ms = round(1000 * (time.perf_counter() - start), 3)
        if single:
            answers = [answers]
        else:
            answers = sorted(answers, key=lambda a: a["index"])
            check([a["index"] for a in answers] == list(range(n)), "Unexpected array order")
        rows = [resident.result(q if single else resident.request(a["id_slot"], inputs[i], budget), a)
                for i, a in enumerate(answers)]
        last = rows[0]["slot"]
        d["cases"].append(dict(step=name, rows=rows, ms=ms))
        print(name, [r["prompt"] for r in rows], [r["cached"] for r in rows], flush=True)
        save()


def finish(log, data):
    markers(log, data["cases"])
    data["folded"] = verify(dict(data, complete=True))
    return data["folded"]


if __name__ == "__main__":
    disable = "no_short_turns"
    a = probe_run.arguments(__doc__, disable)
    probe_run.measure(a, disable, exercise, finish, off=a.off)

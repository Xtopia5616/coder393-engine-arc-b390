"""Measure a single client, then alternate full and partial warm batches."""
import math
from pathlib import Path
import re
from statistics import median
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import probe_run
from scripts import resident
from scripts.compare import check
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


def _stamp(text, match):
    start = text.rfind("\n", 0, match.start()) + 1
    found = re.match(r"\s*(\d+)\.(\d+)\.(\d+)\.(\d+) ", text[start:match.start()])
    check(found is not None, "Missing log timestamp")
    m, s, ms, us = map(int, found.groups())
    check(s < 60 and ms < 1000 and us < 1000, "Malformed log timestamp")
    return ((60*m+s)*1000+ms)*1000+us


def wait_expected(batch, slots):
    # Older traces contain no release timestamps and expected a wait on
    # each transition. Never waive a missing event without timing evidence.
    if "since_release_us" not in batch:
        return True
    ages = batch["since_release_us"]
    check(isinstance(ages, list) and len(ages) == slots and
          all(type(us) is int and us >= 0 for us in ages), "Invalid release ages")
    slot = batch["rows"][0]["slot"]
    check(type(slot) is int and 0 <= slot < slots, "Invalid waiting slot")
    return ages[slot] <= 2_000_000 and any(us <= 2_000_000 for i, us in enumerate(ages) if i != slot)


def markers(text, cases):
    starts = list(re.finditer(r"id +(\d+) \| task (\d+) \| processing task,", text))
    waits = list(re.finditer(r"B390 arrival wait=(\d+) ready=([01])", text))
    check(len(waits) == text.count("B390 arrival wait="), "Partial arrival log")
    released = {}
    for m in re.finditer(r"id +(\d+) \| task (\d+) \| stop processing:", text):
        key = int(m[1]), int(m[2])
        check(key not in released, "Duplicate slot release")
        released[key] = _stamp(text, m)
    cursor = j = 0
    for idx, b in enumerate(cases):
        end = cursor + len(b["rows"])
        ids = {int(m[1]): int(m[2]) for m in starts[cursor:end]}
        check(len(ids) == end-cursor, "Duplicate or missing start")
        for r in b["rows"]:
            r["task"] = ids[r["slot"]]
        if b["mode"] == "leave":
            check(idx and cases[idx-1]["mode"] == "all", "Expected full preceding batch")
            before = sorted((r["slot"], r["task"]) for r in cases[idx-1]["rows"])
            check(all(key in released for key in before), "Missing slot release")
            now = _stamp(text, starts[cursor])
            b["since_release_us"] = [now - released[key] for key in before]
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
        recent = mode == "leave" and wait_expected(b, n)
        if not recent or not d["arrival_us"]:
            check(not b["waits"], f"Unexpected delay in {mode}")
        else:
            check(b["waits"] and all(type(us) is int and us >= 0 and ready in (0, 1)
                                     for us, ready in b["waits"]), "Missing wait")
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


def finish(log, data):
    markers(log, data["cases"])
    data["summary"] = verify(dict(data, complete=True))
    return data["summary"]


if __name__ == "__main__":
    disable = "no_arrival_window"
    a = probe_run.arguments(__doc__, disable)
    probe_run.measure(a, disable, exercise, finish, trace=True, arrival_us=0 if a.off else 20000)

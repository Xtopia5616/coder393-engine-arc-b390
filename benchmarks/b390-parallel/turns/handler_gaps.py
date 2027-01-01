"""Extract handler and slot timing offsets. Neither messages nor absolute times are retained."""
import json
from pathlib import Path
import re
from statistics import median
import sys


def stamp(line):
    v = re.match(r"\s*(\d+)\.(\d+)\.(\d+)\.(\d+) ", line)
    if not v:
        raise ValueError("Unrecognized server log timestamp")
    minute, second, ms, us = map(int, v.groups())
    return ((60*minute + second)*1000 + ms)*1000 + us


def traces(parent):
    d = json.loads((parent/"run.json").read_bytes())
    if not d["complete"] or not d["separate"]:
        raise ValueError("Use completed runs of separate clients")
    n = d["slots"]
    lines = (parent/"server.log").read_text(encoding="utf-8", errors="replace").splitlines()
    starts = [stamp(x) for x in lines if "server_strea: conv_id=" in x]
    launched = [stamp(x) for x in lines if " | processing task," in x]
    waits = [stamp(x) for x in lines if "B390 arrival wait=" in x]
    hits = d["dispatch"]["waits"]
    if len(starts) != len(launched) or len(starts) != n * len(d["cases"]) or len(waits) != len(hits):
        raise ValueError(f"Incorrect event counts {len(starts)} {len(launched)} {len(waits)} {len(hits)}")
    selected = []
    for t in range(len(d["cases"])):
        req = sorted(starts[t*n:(t+1)*n])
        ready = sorted(launched[t*n:(t+1)*n])
        if ready[0] < req[0] or t and req[0] < launched[t*n-1]:
            raise ValueError("Overlapping or reordered log groups")
        observed = [[end-req[0], us, flag] for end, (us, flag) in zip(waits, hits, strict=True)
                    if req[0] <= end < (starts[(t+1)*n] if (t+1)*n < len(starts) else 10**15)]
        selected.append(dict(arrive=[x-req[0] for x in req], admit=[x-req[0] for x in ready],
                             wait=observed))
    verify(d, selected)
    return selected


def verify(d, rows):
    n = d["slots"]
    waits = []
    for t, (x, b) in enumerate(zip(rows, d["cases"], strict=True)):
        if len(b["rows"]) != n or len(x["arrive"]) != n or len(x["admit"]) != n:
            raise ValueError("Wrong handler count")
        if x["arrive"][0] != 0 or x["arrive"] != sorted(x["arrive"]) or x["admit"] != sorted(x["admit"]):
            raise ValueError("Invalid offset order")
        if any(type(v) is not int or v < 0 for v in x["admit"] + x["arrive"]):
            raise ValueError("Invalid timestamp")
        if x["admit"][-1] < x["arrive"][-1] or x["admit"][-1] > 1000*b["ms"]+1000:
            raise ValueError("Handler or admission outside client interval")
        for end, us, flag in x["wait"]:
            if type(end) is not int or end < us or end > 1000*b["ms"]+1000:
                raise ValueError(f"Bad wake time at index {t}")
            waits.append([us, flag])
    if waits != d["dispatch"]["waits"]:
        raise ValueError("Incomplete wake list")


def summary(rows):
    events = [(x, end, flag) for x in rows for end, _, flag in x["wait"]]
    gap = [r["arrive"][-1] for r in rows]
    delay = [r["admit"][-1]-r["admit"][0] for r in rows]
    return [len(rows), sum(v <= 1000 for v in gap), sum(v >= 10000 for v in gap), median(gap), max(gap),
            sum(v <= 10000 for v in delay), median(delay), len(events), sum(flag for *_, flag in events),
            sum(end < r["arrive"][-1] for r, end, _ in events)]


if __name__ == "__main__":
    # Run on the parent folders of the per-run logs, or without arguments on the archives.
    if len(sys.argv) > 1:
        print(json.dumps({Path(p).name: traces(Path(p)) for p in sys.argv[1:]}))
    else:
        root = Path(__file__).resolve().parent
        for name in sorted(root.glob("gaps-*.json")):
            for tag, rows in json.loads(name.read_bytes()).items():
                verify(json.loads((root/(tag+".json")).read_bytes()), rows)
                print(tag, summary(rows))

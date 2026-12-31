"""Diagnose the first differing prediction in a fixed-length, four-slot replay."""
import argparse
import json
import re
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import crossover_long as pair
from scripts import resident
from scripts.compare import check, save_report
from scripts.probe_slots import post


def fetch(base, histories, scored):
    q = resident.request(-1, histories, 64)
    del q["id_slot"]
    q["n_probs"] = 6 if scored else 0
    replies = sorted(post(base, "/completion", q), key=lambda v: v["index"])
    check(len(replies) == len(histories), "Missing response")
    out = []
    scores = []
    for i, (p, r) in enumerate(zip(histories, replies, strict=True)):
        check(r["index"] == i, "Lost request index")
        row = resident.result(resident.request(r["id_slot"], p, 64), r)
        row["ids"] = r["tokens"]
        out.append(row)
        if scored:
            top = r["completion_probabilities"]
            check([x["id"] for x in top] == row["ids"], "Incomplete ranking")
            scores.append([[[x["id"], x["logprob"]] for x in y["top_logprobs"]] for y in top])
    return out, scores


def trace(path, marker, rows, *, shared=False):
    with path.open("rb") as stream:
        stream.seek(marker)
        log = stream.read().decode("utf8", errors="replace")
    # Keep selection, accepted work and timings, excluding all prompt text.
    pattern = (r"id\s+(\d+) \| task \d+ \| b390-round depth=(\d+) cap=(\d+) proposed=(\d+) "
               r"committed=(\d+) us=(\d+) single_us=(\d+) next=(\d+)")
    if shared:
        pattern += r" drafting=(\d+) shared=(\d+)"
    rounds = [[] for row in rows]
    for group in re.findall(pattern, log):
        slot, *event = map(int, group)
        rounds[slot].append(event)
    check(all(rounds), "Missing policy trace")
    return rounds


def first_window(events):
    """Read a full six-step, six-candidate decision with no restricted tail."""
    window = events[:6]
    if len(window) != 6 or any(e[1] != 6 or e[2] > 6 for e in window):
        return None
    committed = sum(e[3] for e in window)
    us = sum(e[4] for e in window)
    baseline = window[-1][5]
    check(all(e[3] > 0 and e[4] > 0 and e[5] == baseline for e in window), "Invalid window")
    return dict(us=us, tokens=committed, unit_ms=round(us/committed/1000, 3),
                threshold_ms=round(1.05*baseline/1000, 3), slow=us > 1.05*baseline*committed,
                poor=committed < 12, next=window[-1][6])


def compare(a, b):
    stats = []
    for i, (x, y) in enumerate(zip(a["rows"], b["rows"], strict=True)):
        check([x[k] for k in ("input", "prompt", "slot")] == [y[k] for k in ("input", "prompt", "slot")],
              "Unmatched work")
        n = next((j for j, (u, v) in enumerate(zip(x["ids"], y["ids"], strict=True)) if u != v), 64)
        row = dict(shared=n)
        if a.get("ranks"):
            m = min(n+1, 64)
            u, v = a["ranks"][i], b["ranks"][i]
            check(len(u) == len(v) == 64 and all(len(q) == 6 for q in u+v), "Bad score count")
            row.update(compared=m, same=sum(l == r for l, r in zip(u[:m], v[:m], strict=True)),
                       first_change=next((j for j in range(m) if u[j] != v[j]), None))
            if n < 64:
                row.update(old=u[n][:2], new=v[n][:2])
        stats.append(row)
    return stats


def overview(data):
    a = data
    cases = a["cases"]
    results = []
    for x, y in zip(cases[2::2], cases[3::2], strict=True):
        old, new = (y, x) if x["selected"] else (x, y)
        check(not old["selected"] and new["selected"], "Not a pair")
        stats = compare(old, new)
        # Per-slot history records target depth, width, proposals, commits,
        # wall time, private baseline, and the updated policy limit.
        u, v = old["rounds"][3], new["rounds"][3]
        def difference(keys):
            return next((i+1 for i, (p, q) in enumerate(zip(u, v))
                         if any(p[k] != q[k] for k in keys)), None)
        result = dict(shared=[x["shared"] for x in stats], decision=difference((6,)), width=difference((1,)),
                      work=difference((0, 1, 2, 3)), scores=sum(z.get("compared", 0) for z in stats),
                      exact=sum(z.get("same", 0) for z in stats),
                      first=[first_window(events) for events in (u, v)])
        results.append(result)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--slots", type=int, choices=(2, 4), default=4)
    p.add_argument("--length", type=int, default=24576)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--cap", type=int, choices=(0, 4, 6), default=0)
    a = p.parse_args()
    a.round_trace = True
    a.generate = True
    a.out.mkdir(parents=True, exist_ok=False)
    d = dict(profile="b390", target="spellbreak", slots=a.slots, length=a.length, complete=False,
             reverse=a.reverse, cap=a.cap, pairs=[], cases=[])
    path = a.out/"run.json"
    try:
        with pair.paired_server(a, d) as (base, choose):
            histories = [resident.history(base, a.length, i) for i in range(a.slots)]
            for i in range(10):
                turn = i-2
                selected = pair.route(turn, 0, a.reverse)
                choose(i, selected)
                marker = (a.out/"server.log").stat().st_size
                rows, scores = fetch(base, histories, turn >= 2)
                rounds = trace(a.out/"server.log", marker, rows)
                d["cases"].append(dict(rows=rows, ranks=scores, selected=selected, rounds=rounds))
                if i >= 3 and i%2 == 1:
                    l, r = d["cases"][-2:]
                    stats = compare(r, l) if l["selected"] else compare(l, r)
                    d["pairs"].append(stats)
                    print("shared", [s["shared"] for s in stats], "scores", [s.get("same") for s in stats], flush=True)
                save_report(path, d)
        pair.inspect_log((a.out/"server.log").read_text(encoding="utf8", errors="replace"), d["cases"])
        check(all(len(c["hits"]) == 1 for c in d["cases"][2:]), "Unverified route")
        d["complete"] = True
    finally:
        save_report(path, d)


if __name__ == "__main__":
    main()

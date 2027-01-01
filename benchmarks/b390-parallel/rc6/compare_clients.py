"""Recompute paired client timings and exact visible-answer scores."""
import json
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from scripts import batch_probe, turn_edges, turn_work
from scripts.compare import check


def read(name):
    return json.loads((HERE/("rc6-"+name+".json")).read_bytes())


def pairs(name, versions):
    rows = {}
    for version in versions:
        a, b = (read(version+name+end) for end in ("", "-r"))
        for d in (a, b):
            check(d["complete"] and d["min_free_mib"] >= 256, "Incomplete measurements")
            check(d["target"] == "spellbreak" and d["profile"] == "b390", "Changed model or profile")
            check(d["runtime"] == "1.1.0-rc." + ("4" if version == "base4-" else "6"), "Wrong version")
            check(len(d["files"]) == 9 and d["files"] == a["files"], "Binary change")
        rows[version] = (a, b)
    return rows


def workload_retries(d):
    count = d.get("connect_retries", 0)
    startup = d.get("startup_connect_retries", 0)
    check(type(count) is int and type(startup) is int and 0 <= startup <= count,
          "Invalid handshake count")
    check(not count or "startup_connect_retries" in d, "Unclassified retry")
    return count - startup


def clean_pairs(before, after):
    # The counter covers warmup and helper calls too. Exclude a whole
    # matched launch if either process retried after readiness. Do not
    # subtract guessed handshake times from individual requests.
    retries, totals, changes = [], [0.0, 0.0], []
    for base, test in zip(before, after, strict=True):
        counts = [workload_retries(run) for run in (base, test)]
        retries.append(counts)
        if any(counts):
            continue
        x, y = ([b["ms"] for b in run["cases"] if b["turn"] >= 0] for run in (base, test))
        check(len(x) == len(y) == 30, "Incomplete retry comparison")
        totals[0] += sum(x)
        totals[1] += sum(y)
        changes.extend(1 - b/a for a, b in zip(x, y, strict=True))
    return dict(retries=retries, batches=len(changes), faster=sum(c > 0 for c in changes),
                seconds=[round(t/1000, 3) for t in totals],
                delta=round(100*median(changes), 2) if changes else None)


def client_trials(length, slots, mode=None):
    versions = ("base4-", "compare-", "")
    prefix = {None: "http", "reuse": "httpkeep", "fresh": "httpfresh"}[mode]
    data = pairs(f"{prefix}{length}x{slots}", versions)
    check(data["compare-"][0]["files"] == data[""][0]["files"], "Not a same-build comparison")
    order = [d for version in versions for d in data[version]]
    if mode:
        order.insert(0, read(f"base4-http{length}x{slots}"))
    batch_probe.compare(order)  # Same schedule and inputs across both launch orders.
    results = {}
    for key in versions:
        totals, timings, gains = [], [], []
        waits, pending_values = [], []
        stats = dict(first=0, top=0, rows=0, saves=0, restores=0, queued=0, folds=0)
        for before, d in zip(data["base4-"], data[key], strict=True):
            check(d["slots"] == slots and d["length"] == length and d["separate"], "Wrong clients")
            check(d.get("http_mode") == mode and d.get("socket_calls") == ([40]*slots if mode else None),
                  "Wrong HTTP connection count")
            check(d["pattern"] == "code" and d["checkpoints"] == 6 and d["rounds"] == 3, "Wrong protocol")
            check(not (d["keep_idle"] or d["no_batch_gemm"] or d["dense_kv"]), "Unexpected switch")
            check(d["no_queue_reuse"] == (key == "compare-") == d["no_short_turns"], "Wrong controls")
            _, entry = batch_probe.compare([before, d])
            check(entry["same_slot"] == entry["rows"] == 41 * slots, "Slot affinity changed")
            stats["first"] += entry["same_first"]
            stats["top"] += entry["same_top6"]
            stats["rows"] += entry["rows"]
            trace = d["dispatch"]
            stats["saves"] += trace["saves"]
            stats["restores"] += trace["restores"]
            stats["queued"] += trace["retained"]
            stats["folds"] += trace.get("merged", 0)
            pending_values.extend(trace["after"])
            check(not pending_values or not key, "Post-save events in control")
            check(all(n <= slots for n in pending_values), "Too many requests for the test schedule")
            waits.extend(trace.get("waits", []))
            check(not waits or key == "", "Unexpected wait in reference")
            times = [b["ms"] for b in d["cases"] if b["turn"] >= 0]
            control = [b["ms"] for b in before["cases"] if b["turn"] >= 0]
            gains.extend(1-y/x for x, y in zip(control, times, strict=True))
            timings.extend(times)
            totals.append(round(sum(times)/1000, 3))
        check(len(timings) == 60, "Incomplete timing")
        stats.update(rechecks=len(pending_values), pending=sum(pending_values),
                     waits=len(waits), wakes=sum(flag for _, flag in waits),
                     delay_ms=round(sum(us for us, _ in waits)/1000, 3),
                     max_ms=max((us for us, _ in waits), default=0)/1000)
        results[key] = dict(ms=round(median(timings), 3), p95=sorted(timings)[56],
                            runs=totals, seconds=round(sum(timings)/1000, 3),
                            clean=clean_pairs(data["base4-"], data[key]),
                            faster=sum(change > 0 for change in gains), delta=round(100*median(gains), 2), **stats)
    return results


def answers(slots):
    data = pairs("work-"+str(slots), ("base4-", ""))
    results = {}
    for key, trials in data.items():
        for d in trials:
            check(d["slots"] == slots and not d["off"] and turn_work.verify(d) == d["summary"],
                  "Invalid client answers")
        results[key] = {}
        for group, rounds, _ in turn_work.GROUPS:
            ms, rows = [], []
            times = []
            for control, d in zip(data["base4-"], trials, strict=True):
                elapsed = 0
                for a, b in zip(control["cases"], d["cases"], strict=True):
                    if b["kind"] == group and b["turn"] > 0:
                        elapsed += b["ms"]
                        ms.append(b["ms"])
                        rows.extend(zip(a["rows"], b["rows"], strict=True))
                times.append(round(elapsed/1000, 3))
            check(len(rows) == 2*rounds*slots, "Bad reply count")
            check(all(a["input"] == b["input"] for a, b in rows), "Changed request")
            results[key][group] = dict(runs=times, seconds=round(sum(ms)/1000, 3), ms=round(median(ms), 3),
                rows=len(rows), same=sum(a["output"] == b["output"] for a, b in rows),
                ok=sum(b["ok"] for _, b in rows), gained=sum(b["ok"] and not a["ok"] for a,b in rows),
                lost=sum(a["ok"] and not b["ok"] for a,b in rows), tokens=sum(b["n"] for _, b in rows),
                folds=sum(b["folded"] > 0 for _, b in rows), hits=sum(b["cached"] >= 512 for _, b in rows))
    return results


def edge_counts(slots):
    off, on = read(f"compare-edges-{slots}"), read(f"edges-{slots}")
    check(off["files"] == on["files"] and off["off"] and not on["off"], "Mismatched fold controls")
    for d in (off, on):
        check(d["slots"] == slots and d["folded"] == turn_edges.verify(d), "Invalid boundary")
    same = dict(rows=0, cached=0, output=0, ranked=0, top=0, long=0, long_equal=0)
    diffs = []
    for a, b in zip(off["cases"], on["cases"], strict=True):
        for i, (x, y) in enumerate(zip(a["rows"], b["rows"], strict=True)):
            check(x["input"] == y["input"], "Different boundary input")
            same["rows"] += 1
            same["cached"] += x["cached"] == y["cached"]
            same["output"] += x["output"] == y["output"]
            if x["output"] != y["output"]:
                diffs.append([a["step"], i, x["n"]])
            if x["n"] == 1:
                same["ranked"] += 1
                same["top"] += x["top"] == y["top"]
            else:
                same["long"] += 1
                same["long_equal"] += x["output"] == y["output"]
    return dict(same, folded=on["folded"], changed=diffs)


def socket_lifetime(length, slots):
    """Keep the serializer and HTTP client fixed while changing only socket use."""
    versions = ("base4-", "compare-", "")
    fresh = pairs(f"httpfresh{length}x{slots}", versions)
    reuse = pairs(f"httpkeep{length}x{slots}", versions)
    out = {}
    for v in versions:
        seconds, matches, count, faster = [], 0, 0, 0
        changes = []
        for x, y in zip(fresh[v], reuse[v], strict=True):
            check(x["files"] == y["files"], "Transport comparison changed build")
            check((x["http_mode"], y["http_mode"]) == ("fresh", "reuse"), "Not a socket comparison")
            for t in (x, y):
                check(t["socket_calls"] == [40]*slots, "Unexpected number of follow-ups")
            _, r = batch_probe.compare([x, y])
            matches += r["same_first"]
            count += r["rows"]
            left, right = ([b["ms"] for b in t["cases"] if b["turn"] >= 0] for t in (x, y))
            check(len(left) == len(right) == 30, "Incorrect number of batches")
            seconds.append([sum(left)/1000, sum(right)/1000])
            faster += sum(a > b for a, b in zip(left, right, strict=True))
            changes.extend(1-b/a for a, b in zip(left, right, strict=True))
        sums = [sum(col) for col in zip(*seconds)]
        out[v] = dict(fresh=round(sums[0], 3), reuse=round(sums[1], 3),
                      delta=round(100 * (1-sums[1]/sums[0]), 2),
                      paired=round(100 * median(changes), 2), faster=faster, same=matches, rows=count)
    return out


def aggregate(data):
    # Keep the unit a batch. Each cell contributes its two startup
    # orders. Use the published cell totals, rounded to milliseconds.
    rows = [cells[length] for result in data.values()
            for cells in (result["fixed"], result["fresh"], result["keep"]) for length in (512, 4096)]
    def total(key):
        return round(sum(row[key]["seconds"] for row in rows), 3)

    baseline, control, current = map(total, ("base4-", "compare-", ""))
    clean = [row[""]["clean"] for row in rows]
    a, b = (round(sum(d["seconds"][k] for d in clean), 3) for k in (0, 1))
    return {"batches": 60*len(rows), "faster": sum(r[""]["faster"] for r in rows),
            "seconds": [baseline, control, current], "save_pct": round(100*(1-current/baseline), 2),
            "control_pct": round(100*(1-current/control), 2), "clean_batches": sum(d["batches"] for d in clean),
            "clean_faster": sum(d["faster"] for d in clean), "clean_seconds": [a, b],
            "clean_pct": round(100*(1-b/a), 2) if a else None,
            "first": sum(r[""]["first"] for r in rows), "rows": sum(r[""]["rows"] for r in rows)}


def report():
    return {n: {"fixed": {length: client_trials(length, n) for length in (512, 4096)},
                "keep": {length: client_trials(length, n, "reuse") for length in (512, 4096)},
                "fresh": {length: client_trials(length, n, "fresh") for length in (512, 4096)},
                "transport": {length: socket_lifetime(length, n) for length in (512, 4096)},
                "answers": answers(n), "edges": edge_counts(n)} for n in (2, 4)}


if __name__ == "__main__":
    data = report()
    print(json.dumps({**data, "aggregate": aggregate(data)}, indent=2))

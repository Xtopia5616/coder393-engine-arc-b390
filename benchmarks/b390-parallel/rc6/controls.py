"""Recompute release controls without running a server or reading local prompts."""
from pathlib import Path
import json
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from scripts import admission, byte_scores, disk_reuse, peer_isolation, report_parallel, resident, warm_peers
from scripts.compare import check
from scripts.concurrency import GROUPS, summarize_burst


def read(tag):
    return json.loads((HERE/(tag+".json")).read_bytes())


def normalized(value):
    return json.loads(json.dumps(value))


def burst(data):
    totals = report_parallel.compare([data])["runs"][0]
    for b in data["batches"]:
        rows = b["rows"]
        group = b["group"]
        check([r["name"] for r in rows] == list(GROUPS[group]), "Unexpected cases")
        check(b == summarize_burst(group, b["repeat"], rows), "Stale batch summary")
        for r in rows:
            for key in ("request", "output"):
                check(re.fullmatch("[a-f0-9]{64}", r[key]), "Invalid digest")
    return totals


def check_health(data):
    n = data["slots"]
    h = data["probe"]
    limits = [r for group in h["tails"] for r in group]
    check([r["limit"] for r in limits] == [1, 2, 3, 4, 5, 6, 7, 8, 9, 14, 15, 16, 17, 23, 31, 32],
          "Missing budget")
    check(all(r["n"] == r["limit"] and r["stop"] == "limit" for r in limits+h["boundary"]), "Bad length")
    check(len(h["codes"]) == 3*n and all(not r["other_code"] for r in h["codes"]), "Code from other slot")
    info = dict(codes=sum(r["ok"] for r in h["codes"]), limits=len(limits), boundary=len(h["boundary"]))
    if "cold_cancellation" in data:
        active = data["cancellation"]
        check(active["donor_ended_early"] and active["peer"]["ok"] and not active["reused"]["failed"],
              "Cancelled peer or failed reuse")
        cold = data["cold_cancellation"]
        check(0 < cold["stopped"] < cold["input"]-2048, "Cold cancel was too late")
        check((cold["reused"][0]["cached"], cold["reused"][0]["prompt"]) == (0, 1536), "Stale history")
        for x, y in zip(cold["reused"], cold["follow"], strict=True):
            check(x["slot"] == y["slot"] and x["n"] == y["n"] == 8, "Lost reuse")
            check(x["cached"]+x["prompt"]+1 == y["cached"]+y["prompt"] and y["prompt"] <= 4, "Bad follow-up")
        info.update(stopped=cold["stopped"], cold=cold["input"],
                    restored=report_parallel.summarize_fold(data["fold_probe"], n, {})["restored"])
    else:
        check(data["ctx"]*n == 8192 and len(h["boundary"]) == n, "Wrong boundary")
        for r in h["boundary"]:
            check(r["cached"] + r["prompt"] + r["limit"] == data["ctx"]-7, "Changed boundary distance")
    return info


def peers(data, size, long_history):
    n = data["slots"]
    info = data["peers"]
    names = ["chat-cold-invoice"] if long_history else ["audio_upload", "invoice"]
    check(bool(data.get("peer_primed")) == long_history, "Unexpected placement")
    check(data["checkpoints"] == (6 if long_history else 0), "Unexpected checkpoint count")
    for r in info["samples"]:
        for i, count in enumerate(r["lengths"]):
            if i != r["slot"]:
                check(count == size+r["step"], "Different peer length")
            elif long_history:
                check(count == 8648+r["step"], "Prior history changed")
    s = peer_isolation.compare_peers(info["samples"], names, n, steps=2)
    check(normalized(s) == {k: v for k, v in info.items() if k != "samples"}, "Stale peer summary")
    return isolation(s, len(info["samples"]))


def isolation(s, count):
    g = s["groups"]
    return dict(rows=count, groups=len(g), groups_passed=sum(r["ok"] for r in g),
                exact=sum(r["same_ranking"] and r["spread"] == 0 for r in g),
                max_spread=max((r["spread"] for r in g), default=None), missing=s["missing"], ok=s["ok"])


def warm(data, mixed):
    n = data["slots"]
    check(data["length"] == (3072 if mixed else 9216), "Wrong prompt length")
    for p in data["processes"]:
        check(p["reload"] and p["batch_widths"] == p["mixed_widths"] == mixed, "Unexpected width")
        check(p["restored_slots"] == list(range(n)), "Incomplete reload")
        check(p["dispatch"]["compact_prefill"], "Prefill disabled")
        if mixed:
            check(p["dispatch"]["mixed_graphs"] >= 2, "No mixed decode")
    s = warm_peers.compare(data["processes"], n)
    check(normalized(s) == data["comparison"], "Stale reload summary")
    return isolation(s, s["scored"])


def disk(data):
    a, b = data["processes"]
    check(a["loads"] == 0 and a["cache_bytes"] > 0, "Cold cache not empty on start or absent on exit")
    disk_reuse.validate(a["batch"], b["batch"], b["loads"])
    def info(p):
        batch = p["batch"]
        return [round(batch["wall_s"], 3), sum(r["prompt"] for r in batch["rows"]),
                sum(r["cached"] for r in batch["rows"]), len(batch["failed"])]
    return dict(loads=b["loads"], cold=info(a), warm=info(b))


def admission_stats(n):
    off, on = (read(f"rc6-admit{n}" + suffix) for suffix in ("-off", ""))
    check(off["files"] == on["files"] and off["slots"] == on["slots"] == n, "Different runtime or slots")
    for d, mode in ((off, True), (on, False)):
        check(d["no_queue_reuse"] == mode and admission.verify(d) == d["cache"], "Wrong queue mode")
    pairs = [(x, y) for a, b in zip(off["cases"], on["cases"], strict=True)
             for x, y in zip(a["rows"], b["rows"], strict=True)]
    check(all(x["input"] == y["input"] for x, y in pairs), "Unmatched prompts")
    return dict(rows=len(pairs), off=off["cache"], on=on["cache"],
                same={k: sum(x[k] == y[k] for x, y in pairs) for k in ("slot", "cached", "output", "top")})


def check_one(name, data):
    n = data["slots"]
    if name.startswith("disk"):
        return disk(data)
    if name.startswith(("warm", "together")):
        return warm(data, name.startswith("together"))
    if name.startswith("pinned"):
        check(data["batch_widths"] and data["rounds"] == 3 and data["length"]*n == 32768, "Wrong plan")
        result = resident.compare([data])[0]
        return {k: result[k] for k in ("initial", "fixed", "generated", "median_ms")}
    if name.startswith("bytes"):
        scores = byte_scores.evaluate(data)
        check(data["scores"] == scores, "Mismatched piece counts")
        return scores
    t = burst(data)
    out = dict(checked=t["checked"], passed=t["passed"], checks=t["checks"],
               failed=[r["name"] for b in data["batches"] if b["repeat"] >= 0
                       for r in b["rows"] if r["ok"] is False])
    if name.startswith(("boundary", "health")):
        out.update(check_health(data))
    if name.startswith(("peer", "history")):
        out.update(peers(data, int(name.split("-")[1]), name.startswith("history")))
    if name.startswith("stagger"):
        out["streams"] = t["staggered"]
    if name == "dense":
        check(data["dense"] and not data["dispatch"]["compact_prefill"] and not data["cold_tail"],
              "Expected dense control")
    check(out["checked"] == out["passed"] + len(out["failed"]), "Inconsistent task grade count")
    return out


def controls():
    results = {name: check_one(name, read("rc6-"+name)) for name in ("original", "dense", "bytes1")}
    for n in (2, 4):
        for group in ("health", "boundary", "disk", "warm", "together", "pinned", "stagger", "bytes"):
            name = group + str(n)
            results[name] = check_one(name, read("rc6-"+name))
        for length in (7, 137 if n == 2 else 67, 513):
            name = f"peer{n}-{length}"
            results[name] = check_one(name, read("rc6-"+name))
        results[f"admit{n}"] = admission_stats(n)
    for length in (7, 513):
        name = f"history2-{length}-primed"
        results[name] = check_one(name, read("rc6-"+name))
    return results


if __name__ == "__main__":
    print(json.dumps(controls(), indent=2))

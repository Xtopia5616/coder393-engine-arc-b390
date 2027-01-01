"""Compare two prompt-cache modes on identical rotation and chat inputs."""
from collections import Counter
import json
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from scripts import cache_rotation, report_parallel
from scripts.compare import check


def read(tag):
    return json.loads((HERE/(tag+".json")).read_bytes())


def scenarios():
    for n in (2, 4):
        for edit in (0, 8 if n == 2 else 64):
            yield f"j{n}x3-4096-{512 if n == 2 else 1024}-{edit}-2", edit == 0, False
    for case in ("rotate2-small", "rotate2-normal", "rotate2-tail", "rotate4-normal", "rotate4-change"):
        yield case, True, case.endswith(("tail", "change"))


def packed(data):
    p = data.get("pack", {})
    return dict(evicted=data["evicted"], encoded=p.get("points", 0),
                decoded=p.get("restored", 0), audited=p.get("audited", 0),
                saved_mib=round(p.get("bytes", 0)/2**20, 2),
                pack_ms=round(p.get("pack_us", 0)/1000, 2), unpack_ms=round(p.get("unpack_us", 0)/1000, 2))


def reused(rows):
    """Distribution of prompt tokens still evaluated after a nonzero cache hit."""
    return dict(sorted(Counter(r["prompt"] for r in rows if r["cached"] > 0).items()))


def rotation():
    result = {}
    for key, earlier, audit in scenarios():
        names = (["off6-"+key] if earlier else []) + ["rc6-"+key] + (["audit6-"+key] if audit else [])
        runs = [read(name) for name in names]
        check(all(r["files"] == runs[0]["files"] for r in runs), "Unexpected runtime")
        reports = cache_rotation.compare(runs)
        for name, run, report in zip(names, runs, reports, strict=True):
            hits = reused(r for case in run["cases"] if case["turn"] > 0 for r in case["rows"])
            check(sum(hits.values()) == sum(report["hits"]), "Stale hit count")
            r = report["returns"]
            result[name] = dict(slots=report["slots"], conversations=report["conversations"],
                                edit=report["edit_tail"], joint=report["joint"], ram=report["cache_ram_mib"],
                                peak=report["cache_peak_mib"], first=round(report["initial_ms"]/1000, 3),
                                again=round(report["return_ms"]/1000, 3), hits=sum(report["hits"]), reused=hits,
                                prompt=sum(report["recomputed"]), rows=r["rows"], same=r["same_first"],
                                top=r["same_top6"], **packed(report))
    return result


def chat(a, b):
    check(a["files"] == b["files"] and a["cache_pack"] == "off" and b["cache_pack"] == "auto", "Unmatched mode")
    check(a["slots"] == b["slots"] == 4 and a["cache_ram_mib"] == b["cache_ram_mib"], "Changed cache limit")
    result = []
    for trial in (a, b):
        view = report_parallel.compare([trial])["runs"][0]
        rows, failures, elapsed = [], [], []
        for turn in range(3):
            this = [batch for batch in trial["batches"] if batch["repeat"] == turn]
            check(this, "No chat measurements")
            for batch in this:
                failures.extend(batch["failed"])
                rows.extend(batch["rows"])
            elapsed.append(sum(batch["wall_s"] for batch in this))
        if not result:
            baseline = rows
        check(all(x["request"] == y["request"] for x, y in zip(rows, baseline, strict=True)), "Changed prompt")
        check(sum(r["ok"] for r in rows) == view["passed"] and len(rows) == view["checked"], "Stale verdicts")
        result.append(dict(passed=view["passed"], checked=view["checked"], seconds=round(median(elapsed), 3),
                           prompt=sum(r["prompt"] for r in rows), tokens=sum(r["n"] for r in rows), reused=reused(rows),
                           exact=sum(x["output"] == y["output"] for x, y in zip(rows, baseline, strict=True)),
                           failed=dict(Counter(failures)), warmup=dict(Counter(view["warmup_failed"])),
                           peak=trial["dispatch"]["prompt_cache"]["peak_mib"], **packed(view["cache_activity"])))
    return result


def chats():
    result = {}
    for key in ("desk4-512", "desk4-1024", "long4-1024"):
        names = ["off6-"+key, "rc6-"+key]
        result.update(zip(names, chat(*map(read, names)), strict=True))
    return result


if __name__ == "__main__":
    print(json.dumps(dict(rotation=rotation(), chats=chats()), indent=2))

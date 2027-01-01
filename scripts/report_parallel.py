"""Compare paired runs from scripts/concurrency.py. No server or model required."""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import median
import sys


def require(ok, message):
    if not ok:
        raise ValueError(message)


def summarize_fold(data, slots, signatures):
    """Validate a history substitution and the following changed-system control."""
    batches = data.get("batches", [])
    require(slots in (2, 4) and [b["turn"] for b in batches] == list(range(12)), "Missing fold round")
    previous = [0] * slots
    for turn, batch in enumerate(batches):
        rows = batch["rows"]
        require([r["slot"] for r in rows] == list(range(slots)), "Invalid fold slot order")
        for i, r in enumerate(rows):
            require(r.get("observed_slot") in (i, None), "Fold slot changed")
            sig = (r["request"], r["input"], r["common"])
            require(re.fullmatch("[a-f0-9]{64}", r["request"]) and
                    signatures.setdefault((turn, i), sig) == sig, "Fold input changed")
            require(all(type(r[k]) is int for k in ("cached", "common", "input")) and
                    r["input"] > 0 and 0 <= r["cached"] <= r["common"] <= min(previous[i], r["input"]),
                    "Invalid fold prefix")
            require(math.isfinite(r["prompt_ms"]) and r["prompt_ms"] >= 0, "Invalid fold time")
            if turn == 9:
                require(r["input"] > 2048, "Fold history too short")
            if turn == 10:
                require(r["common"] > 512, "Missing shared system prefix")
            if turn == 11:
                require(r["common"] < 128, "Missing changed-system control")
            require(r["ok"] is (turn != 10 or r["cached"] >= r["common"] - 32), "Fold verdict differs")
            previous[i] = r["input"]
    rows = batches[10]["rows"]
    require(data.get("ok") is all(r["ok"] for r in rows), "Fold summary differs")
    return dict(restored=sum(r["ok"] for r in rows), common=sum(r["common"] for r in rows),
                cached=sum(r["cached"] for r in rows), prompt_ms=median(r["prompt_ms"] for r in rows),
                changed_max=max(r["cached"] for r in batches[11]["rows"]))


TAIL = {"resume_ms", "tail_max_ms", "tail_stalls"}


def validate_tail(r):
    require(TAIL <= r.keys(), "Partial post-arrival metrics")
    if not r["overlap"]:
        require(all(r[k] is None for k in TAIL), "Post-arrival metrics without overlap")
        return

    def valid(v):
        return type(v) in (int, float) and math.isfinite(v) and 0 <= v <= r["max_gap_ms"]

    gap, stalls = r["tail_max_ms"], r["tail_stalls"]
    require(valid(r["resume_ms"]), "Invalid resume delay")
    require(type(stalls) is int and 0 <= stalls < r["after"], "Invalid post-arrival stall count")
    if r["after"] == 1:
        require(gap is None, "Unexpected gap after the final chunk")
    else:
        require(valid(gap) and (gap >= 250) == (stalls > 0), "Invalid post-arrival interval")


def summarize_staggered(data, slots):
    """Count overlapping streams and summarize the worst gap per burst."""
    groups = {}
    tail = any(TAIL.intersection(r) for b in data["batches"] for r in b["rows"])
    for b in data["batches"]:
        rows = b["rows"]
        require(slots in (2,4) and [r["slot"] for r in rows]==list(range(slots)), "Staggered slot order")
        require(b["follower"] == rows[-1]["name"], "Wrong follower")
        require(TAIL.isdisjoint(rows[-1]), "Unexpected metrics on follower")
        require(all(r["cached"]==0 and r["n"]>0 for r in rows), "Non-cold staggered request")
        require(max(r["end_ms"] for r in rows)==b["wall_ms"]>0, "Wrong staggered duration")
        require(all(r["ok"] is True or r["ok"] is False or r["ok"] is None for r in rows), "Bad staggered grade")
        overlaps = all(r["overlap"] for r in rows[:-1])
        for r in rows[:-1]:
            if r["overlap"]:
                require(r["chunks"]>=2 and 0<r["after"]<=r["chunks"] and
                        r["max_gap_ms"] is not None and 0<=r["max_gap_ms"]<=b["wall_ms"],
                        "Missing inter-chunk gap")
            if tail:
                validate_tail(r)
        good = overlaps and all(r["first_ms"] is not None and r["ok"] is not False for r in rows)
        require(good is b["ok"], "Staggered verdict differs")
        groups.setdefault(b["follower"],[]).append(b)
    require(set(groups)=={"prefix0","audio_upload"} and
            len({len(v) for v in groups.values()})==1, "Missing staggered test")
    require(data.get("ok") is all(b["ok"] for b in data["batches"]), "Staggered success flag differs")
    output = {}
    for name, batches in groups.items():
        require([b["repeat"] for b in batches]==list(range(len(batches))), "Missing staggered repeat")
        requests = [[(r["name"],r["request"]) for r in b["rows"]] for b in batches]
        require(all(s==requests[0] for s in requests), "Changed staggered input")
        overlaps = [b for b in batches if all(r["overlap"] for r in b["rows"][:-1])]
        first = [b["rows"][-1]["first_ms"] for b in batches]
        grades = [r["ok"] for b in batches for r in b["rows"]]
        output[name] = dict(runs=len(batches),overlapping=len(overlaps),passed=sum(b["ok"] for b in batches),
            correct=grades.count(True),checked=len(grades)-grades.count(None),ungraded=grades.count(None),
            max_gap_ms=median(max(r["max_gap_ms"] for r in b["rows"][:-1]) for b in overlaps)
                if len(overlaps)==len(batches) else None,
            follower_first_ms=median(first) if None not in first else None,
            wall_ms=median(b["wall_ms"] for b in batches))
        if tail:
            leaders = [r for b in batches for r in b["rows"][:-1]]
            gaps = sum(r["tail_max_ms"] is not None for r in leaders)
            complete = len(overlaps) == len(batches)

            def worst(key):
                return median(max(r[key] for r in b["rows"][:-1]) for b in batches)

            output[name].update(leaders=len(leaders), tails_with_gaps=gaps,
                resume_ms=worst("resume_ms") if complete else None,
                tail_max_ms=worst("tail_max_ms") if gaps == len(leaders) else None,
                tail_stalls=sum(r["tail_stalls"] for r in leaders) if complete else None)
    return output


def first_latency(rows):
    """Nearest-rank p95 of all measured clients. Missing text stays visible."""
    values = []
    missing = 0
    for row in rows:
        value = row.get("first_ms")
        if value is None:
            missing += 1
            continue
        require((type(value) is int or type(value) is float and math.isfinite(value)) and value >= 0,
                "Invalid first_ms")
        values.append(value)
    if missing or not values:
        return None, missing
    # ceil(95 * N / 100) - 1, with no floating-point boundary error.
    return sorted(values)[(95 * len(values) - 1) // 100], 0


def display_p95(value):
    if value is None:
        return "-"
    # Round nonnegative samples half up only at display time. Do not add
    # 0.5 to a value just below the tie as the sum may round to an integer.
    whole = math.floor(value)
    return str(whole + int(value - whole >= 0.5))


def cache_activity(data):
    """Count released snapshot references separately from full prompt evictions."""
    trace = data.get("dispatch", {})
    if not {"cache_evictions", "cache_trim", "cache_pack"}.intersection(trace):
        return None
    evictions = trace.get("cache_evictions")
    require(type(evictions) is int and evictions >= 0, "Invalid eviction count")
    trim = trace.get("cache_trim", dict(events=0, points=0, bytes=0))
    require(isinstance(trim, dict) and all(type(trim.get(k)) is int for k in ("events", "points", "bytes")),
            "Invalid pressure statistics")
    if "cache_trim" in trace:
        require(0 < trim["events"] <= trim["points"] <= trim["bytes"] and not data.get("no_cache_trim") and
                not data.get("keep_checkpoints"), "Unexpected checkpoint removal")
    result = dict(evicted=evictions, trimmed_points=trim["points"], trimmed_bytes=trim["bytes"],
                  trim_events=trim["events"])
    mode = data.get("cache_pack", "auto")
    require(mode in ("auto", "off", "audit"), "Invalid cache mode")
    if "cache_pack" in trace:
        pack = trace["cache_pack"]
        keys = ("events", "points", "bytes", "audited", "restored", "pack_us", "unpack_us")
        require(isinstance(pack, dict) and all(type(pack.get(k)) is int and pack[k] >= 0 for k in keys),
                "Invalid cache pack statistics")
        require(mode != "off" and not data.get("keep_checkpoints") and not trim["points"] and
                0 < pack["events"] <= pack["points"] <= pack["bytes"] and pack["restored"] <= pack["points"] and
                pack["audited"] == (pack["points"] if mode == "audit" else 0), "Unexpected RAM encoding")
        result["pack"] = dict(pack)
    return result


def slot_activity(data):
    """Validate observed server events. Missing diagnostics do not imply zero activity."""
    trace = data.get("dispatch", {})
    result = {}
    if "idle_cache" in trace:
        idle = trace["idle_cache"]
        keys = ("saves", "restores", "retained")
        require(isinstance(idle, dict) and all(type(idle.get(k)) is int and idle[k] >= 0 for k in keys),
                "Invalid idle cache counts")
        require(not (idle["retained"] and data.get("no_queue_reuse")), "Unexpected queued continuation")
        result.update({k: idle[k] for k in keys})
    if "queue_replays" in trace:
        require(type(trace["queue_replays"]) is int and 0 <= trace["queue_replays"] <= result.get("retained", 0),
                "Replays exceed queued continuations")
    if "batch_gemm" in trace:
        kernels = trace["batch_gemm"]
        require(isinstance(kernels, list) and all(isinstance(k, str) and
                re.fullmatch(r"b390_[a-z0-9_]{1,48}", k) for k in kernels) and
                kernels == sorted(set(kernels)), "Invalid batch kernels")
        require(not (kernels and data.get("no_batch_gemm")), "Unexpected batch kernel")
        result["batch_gemm"] = kernels
    if "idle_pending" in trace:
        pending = trace["idle_pending"]
        require(isinstance(pending, list) and all(type(n) is int and n > 0 for n in pending) and
                len(pending) == trace.get("idle_rechecks"), "Invalid post-save admissions")
    require(not (trace.get("idle_rechecks") and data.get("no_queue_reuse")), "Disabled post-save admissions")
    controls = {
        "short_turns": "no_short_turns",
        "idle_rechecks": "no_idle_recheck",
        "queue_replays": "no_queue_replay",
        "draft_tails": "no_draft_tail",
        "arrival_waits": "no_arrival_window",
        "batch_attention": "no_batch_attention",
    }
    for name, disabled in controls.items():
        if name in trace:
            count = trace[name]
            require(type(count) is int and count >= 0, f"Invalid count for {name}")
            require(not (count and data.get(disabled)), f"Contradictory control for {name}")
            result[name] = count
    return result


def compare(runs):
    require(len(runs) > 0, "Provide one or more runs")
    output = {"target": runs[0]["target"], "total_ctx": runs[0]["total_ctx"], "runs": []}
    order = None
    fold_inputs = {}
    for run in runs:
        require(run.get("complete") is True, "Incomplete run")
        require(run["target"] == output["target"] and run["total_ctx"] == output["total_ctx"],
                "Model or total context differs")
        require(run["slots"] * run["ctx"] == run["total_ctx"], "Per-slot context differs from advertised size")
        series = [(b["repeat"], b["group"], [(r["name"], r["request"]) for r in b["rows"]]) for b in run["batches"]]
        require(order is None or series == order, "Different requests, warm-up or batch ordering")
        order = series
        keys = [(i, name) for i, name, _ in series]
        require(len(set(keys)) == len(keys), "Repeated batch")
        groups = {}
        measured = set()
        warm_failures = []
        for batch in run["batches"]:
            require(batch["rows"] and batch["wall_s"] > 0, "Empty batch")
            require(all(r["ok"] is True or r["ok"] is False or r["ok"] is None
                        for r in batch["rows"]), "Invalid verdict")
            bad = [r["name"] for r in batch["rows"] if r["ok"] is False]
            require(bad == batch["failed"], "Failure counts do not match")
            if batch["repeat"] < 0:
                warm_failures.extend(bad)
                continue
            measured.add(batch["repeat"])
            groups.setdefault(batch["group"], []).append(batch)
        require(measured and measured == set(range(len(measured))), "Missing measured repeats")
        checks = {key: run[key].get("ok") is True for key in
                  ("probe", "hot_cache", "peers", "prefix_probe", "growth", "fold_probe", "staggered",
                   "cold_cancellation") if key in run}
        if "cancellation" in run:
            cancel = run["cancellation"]
            checks["cancellation"] = cancel.get("donor_ended_early") is True and \
                cancel.get("peer", {}).get("ok") is True and cancel.get("reused", {}).get("failed") == []
        # Before --cache-ram was exposed, this benchmark always launched with 1024 MiB.
        budget = run.get("cache_ram_mib", 1024)
        require(type(budget) is int and budget > 0, "Invalid prompt cache budget")
        cache = run.get("dispatch", {}).get("prompt_cache")
        if cache:
            require(cache.get("limit_mib") == budget, "Prompt cache budget differs from the server log")
        result = dict(slots=run["slots"], runtime=run.get("runtime"), ctx=run["ctx"], checks=checks,
                      cache_ram_mib=budget,
                      ready_s=run.get("ready_s"), min_free_mib=run.get("min_free_mib"),
                      repeats=len(measured), warmup_failed=warm_failures, groups={})
        observed = slot_activity(run)
        if observed:
            result["slot_activity"] = observed
        activity = cache_activity(run)
        if activity is not None:
            result["cache_activity"] = activity
        if "batch_size" in run:
            result["batch_size"] = run["batch_size"]
            result["ub512_mode"] = run.get("ub512_mode")
        if "fold_probe" in run:
            result["fold"] = summarize_fold(run["fold_probe"], run["slots"], fold_inputs)
        if "staggered" in run:
            require(run.get("batch_size") in (128,256,512,768,1024), "Missing or unsupported staggered batch size")
            result["staggered"] = summarize_staggered(run["staggered"],run["slots"])
            require(all(r["runs"]==len(measured) for r in result["staggered"].values()), "Staggered count differs")
        for name, batches in groups.items():
            require(len(batches) == len(measured), f"Missing {name} measurements")
            requests = [(r["name"], r["request"]) for r in batches[0]["rows"]]
            require(all(requests == [(r["name"], r["request"]) for r in b["rows"]] for b in batches),
                    "Changed request between repetitions")
            rows = [r for b in batches for r in b["rows"]]
            p95, missing = first_latency(rows)
            first = [b["last_first_ms"] for b in batches]
            times = [b["wall_s"] for b in batches]
            failed = [r["name"] for r in rows if r["ok"] is False]
            wall = median(times)
            base = output["runs"][0]["groups"][name] if output["runs"] else None
            ratio = round(base["wall_s"]/wall, 3) if base else 1.0
            # An early stop may be faster than a valid answer. Preserve all
            # timings but qualify the comparison at the group level.
            visible = not failed and None not in first
            comparable = visible and (base is None or base["complete_outputs"])
            result["groups"][name] = dict(
                clients=len(requests), checked=sum(r["ok"] is not None for r in rows),
                passed=sum(r["ok"] is True for r in rows), ungraded=sum(r["ok"] is None for r in rows),
                failed=failed, wall_s=wall, min_s=min(times), max_s=max(times),
                complete_outputs=visible, wall_ratio=ratio, speedup=ratio if comparable else None,
                sum_tps=median(b["sum_tps"] for b in batches),
                last_first_ms=None if None in first else median(first),
                first_p95_ms=p95, first_missing=missing,
                cached=median(sum(r["cached"] for r in b["rows"]) for b in batches),
                tokens=median(sum(r["n"] for r in b["rows"]) for b in batches))
        groups = result["groups"].values()
        for count in ("checked", "passed", "ungraded"):
            result[count] = sum(row[count] for row in groups)
        output["runs"].append(result)
    output["ok"] = all(run["checked"] == run["passed"] and all(run["checks"].values())
                       for run in output["runs"])
    return output


def render(report):
    print("| batch | runtime | slots | cache MiB | clients | passed/checked | ungraded | median s | speedup | tokens/s | last first ms | "
          "p95 first ms | missing first |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for group in report["runs"][0]["groups"]:
        for run in report["runs"]:
            row = run["groups"][group]
            first = row["last_first_ms"]
            factor = "-" if row["speedup"] is None else f'{row["speedup"]:.2f}x'
            print(f'| {group} | {run.get("runtime") or "-"} | {run["slots"]} | '
                  f'{run["cache_ram_mib"]} | {row["clients"]} | '
                  f'{row["passed"]}/{row["checked"]} | '
                  f'{row["ungraded"]} | {row["wall_s"]:.3f} | {factor} | '
                  f'{row["sum_tps"]:.2f} | {round(first) if first is not None else "-"} | '
                  f'{display_p95(row["first_p95_ms"])} | {row["first_missing"]} |')
    print()
    print("Speedup is omitted for failed or incomplete output in either measured group. "
          "Ungraded rows measure generation time only.")
    for run in report["runs"]:
        checks = " ".join(f"{key}={'PASS' if ok else 'FAIL'}" for key, ok in run["checks"].items())
        warm = ", ".join(run["warmup_failed"]) or "none"
        print(f'- {run.get("runtime") or "-"}, {run["slots"]} slot(s), {run["passed"]}/{run["checked"]} passed, '
              f'{run["ungraded"]} ungraded, warm-up failures {warm} {checks}'.rstrip())
        if "slot_activity" in run:
            values = run["slot_activity"]
            details = [f"{k}={','.join(v) if isinstance(v, list) else v}" for k,v in values.items()]
            print("  + server log including warm-up, " + ", ".join(details))
        if "cache_activity" in run:
            row = run["cache_activity"]
            print(f'  + evicted {row["evicted"]} prompts')
            if row["trimmed_points"]:
                print(f'  + dropped {row["trimmed_points"]} checkpoint references '
                      f'({row["trimmed_bytes"] / 1048576:.1f} MiB of cache accounting)')
            if "pack" in row:
                s = row["pack"]
                print(f'  + packed {s["points"]} checkpoints, restored {s["restored"]}, audited {s["audited"]}, '
                      f'{s["bytes"]/1048576:.1f} MiB saved cumulatively, '
                      f'{s["pack_us"]/1000:.1f} ms encoding, {s["unpack_us"]/1000:.1f} ms decoding')
        if "fold" in run:
            row = run["fold"]
            print(f'  + restored {row["restored"]}/{run["slots"]}, cached {row["cached"]}/{row["common"]} shared '
                  f'tokens, median prefill {row["prompt_ms"]:.1f} ms, changed-system max {row["changed_max"]}')
        for name, row in run.get("staggered",{}).items():
            def ms(key):
                return "-" if row[key] is None else str(round(row[key]))
            print(f'  + batch {run["batch_size"]}, {name}: {row["passed"]}/{row["runs"]} bursts passed, '
                  f'{row["correct"]}/{row["checked"]} requests correct, {row["ungraded"]} ungraded, '
                  f'{row["overlapping"]} overlapped, median worst gap {ms("max_gap_ms")} ms, '
                  f'follower first {ms("follower_first_ms")} ms, finish {ms("wall_ms")} ms')
            if "resume_ms" in row:
                print(f'    median worst resume {ms("resume_ms")} ms, later gap {ms("tail_max_ms")} ms '
                      f'({row["tails_with_gaps"]}/{row["leaders"]} streams with intervals), '
                      f'later gaps >=250 ms: {ms("tail_stalls")}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+", help="run.json files in comparison order, baseline first")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args()
    report = compare([json.loads(path.read_text(encoding="utf-8")) for path in args.paths])
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        render(report)
    return int(not report["ok"])


if __name__ == "__main__":
    sys.exit(main())

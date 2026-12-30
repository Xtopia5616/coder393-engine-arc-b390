"""Compare paired runs from scripts/concurrency.py. No server or model required."""
import argparse
import json
from pathlib import Path
from statistics import median
import sys


def require(ok, message):
    if not ok:
        raise ValueError(message)


def compare(runs):
    require(len(runs) > 0, "Provide one or more runs")
    output = {"target": runs[0]["target"], "total_ctx": runs[0]["total_ctx"], "runs": []}
    order = None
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
            bad = [r["name"] for r in batch["rows"] if r["ok"] is False]
            require(bad == batch["failed"], "Failure counts do not match")
            if batch["repeat"] < 0:
                warm_failures.extend(bad)
                continue
            measured.add(batch["repeat"])
            groups.setdefault(batch["group"], []).append(batch)
        require(measured and measured == set(range(len(measured))), "Missing measured repeats")
        checks = {key: run[key].get("ok") is True for key in
                  ("probe", "hot_cache", "peers", "prefix_probe", "growth", "fold_probe") if key in run}
        if "cancellation" in run:
            cancel = run["cancellation"]
            checks["cancellation"] = cancel.get("donor_ended_early") is True and \
                cancel.get("peer", {}).get("ok") is True and cancel.get("reused", {}).get("failed") == []
        result = dict(slots=run["slots"], runtime=run.get("runtime"), ctx=run["ctx"], checks=checks,
                      ready_s=run.get("ready_s"), min_free_mib=run.get("min_free_mib"),
                      repeats=len(measured), warmup_failed=warm_failures, groups={})
        for name, batches in groups.items():
            require(len(batches) == len(measured), f"Missing {name} measurements")
            requests = [(r["name"], r["request"]) for r in batches[0]["rows"]]
            require(all(requests == [(r["name"], r["request"]) for r in b["rows"]] for b in batches),
                    "Changed request between repetitions")
            rows = [r for b in batches for r in b["rows"]]
            first = [b["last_first_ms"] for b in batches]
            times = [b["wall_s"] for b in batches]
            failed = [r["name"] for r in rows if r["ok"] is False]
            wall = median(times)
            base = output["runs"][0]["groups"][name]["wall_s"] if output["runs"] else wall
            result["groups"][name] = dict(
                clients=len(requests), checked=sum(r["ok"] is not None for r in rows),
                passed=sum(r["ok"] is True for r in rows), ungraded=sum(r["ok"] is None for r in rows),
                failed=failed, wall_s=wall, min_s=min(times), max_s=max(times),
                speedup=round(base/wall, 3), sum_tps=median(b["sum_tps"] for b in batches),
                last_first_ms=None if None in first else median(first),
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
    print("| batch | slots | clients | passed/checked | ungraded | median s | speedup | tokens/s | last first ms |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for group in report["runs"][0]["groups"]:
        for run in report["runs"]:
            row = run["groups"][group]
            first = row["last_first_ms"]
            print(f'| {group} | {run["slots"]} | {row["clients"]} | {row["passed"]}/{row["checked"]} | '
                  f'{row["ungraded"]} | {row["wall_s"]:.3f} | {row["speedup"]:.2f}x | '
                  f'{row["sum_tps"]:.2f} | {round(first) if first is not None else "-"} |')
    print()
    for run in report["runs"]:
        checks = " ".join(f"{key}={'PASS' if ok else 'FAIL'}" for key, ok in run["checks"].items())
        warm = ", ".join(run["warmup_failed"]) or "none"
        print(f'- {run["slots"]} slot(s), {run["passed"]}/{run["checked"]} passed, '
              f'{run["ungraded"]} ungraded, warm-up failures {warm} {checks}'.rstrip())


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

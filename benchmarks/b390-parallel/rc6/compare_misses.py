"""Pair ordinary prompt-cache misses against identical forced-cold requests."""
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
base = runpy.run_path(str(HERE / "compare_runs.py"))
check = base["check"]
GROUPS = {key: names for key, names in base["GROUPS"].items()
          if key.startswith("one-") or key in ("two-8k", "four-4k")}


def miss_name(name):
    for prefix in ("daily-", "base4-", "base5-"):
        if name.startswith(prefix):
            return prefix + "miss-" + name[len(prefix):]
    return "miss-" + name


def matched(forced, miss):
    # compare_replays intentionally disallows pooling these modes. Validate
    # them separately, then check prompt identity and the actual dispatch.
    for run in (forced, miss):
        base["resident"].compare_replays([run])
    check(forced.get("cache_miss", False) is False and miss.get("cache_miss") is True,
          "Expected a bypass and a cache miss")
    keys = ("runtime", "files", "target", "slots", "active", "layout", "cache_ram_mib",
            "length", "rounds", "ctx", "cold_tail", "compact_prefill")
    check(all(forced[k] == miss[k] for k in keys), "Changed configuration")
    for d in (forced, miss):
        check(d["layout"] == "normal" and not any(v for k, v in d.items() if k.startswith("no_")),
              "Non-default settings")
    if miss["cold_tail"]:
        check("deferred_tokens" in miss.get("dispatch", {}), "Missing dispatch counters")
    check(not miss.get("dispatch", {}).get("deferred_tokens", 0), "Deferred draft on cache miss")
    same = {"cold": 0, "resume": 0}
    for x, y in zip(forced["cases"], miss["cases"], strict=True):
        for u, v in zip(x["rows"], y["rows"], strict=True):
            check(u["input"] == v["input"], "Different first-token replacement")
            if x["turn"] >= 0:
                same[x["group"]] += u["output"] == v["output"]
    return dict(skipped=forced.get("dispatch", {}).get("deferred_tokens", 0), **same)


def group(names):
    result = base["group"](tuple(miss_name(n) for n in names))
    control = {}
    for name in names:
        forced = base["load_series"](name)
        tested = base["load_series"](miss_name(name))
        checks = [matched(a, b) for a, b in zip(forced, tested, strict=True)]
        control[name] = {k: sum(s[k] for s in checks) for k in ("skipped", "cold", "resume")}
        control[name]["forced_ms"] = base["summarize"](forced)["median_ms"]
    return dict(**result, control=control)


if __name__ == "__main__":
    print(json.dumps({k: group(v) for k, v in GROUPS.items()}, indent=2))

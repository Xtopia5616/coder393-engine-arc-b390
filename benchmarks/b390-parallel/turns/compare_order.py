"""Separate arrival-order effects from final-block selection using saved runs."""
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
driver = runpy.run_path(str(HERE / "gated_tail.py"))
check = driver["check"]


def load(mode, threshold):
    name = f"u4-{mode}-{threshold}"
    return name, json.loads((HERE / (name + ".json")).read_bytes())


def score(mode, threshold, d, ref):
    for item, wanted in ((d, threshold), (ref, 0)):
        driver["verify"](item)
        check(item["mode"] == "mixed" and item["slots"] == 4, "Wrong schedule")
        check(item["threshold"] == wanted, "Control changed")
    check(d["files"] == ref["files"] and d["forced_ids"] == ref["forced_ids"], "Wrong control")
    check(d.get("ordered", False) == (mode in ("array", "pinned")), "Initial mode changed")
    check(d.get("retain", False) == (mode == "pinned"), "Eviction flag changed")
    tasks = d["tasks"][0]
    order = sorted(range(4), key=lambda slot: tasks[slot])
    if d.get("ordered"):
        check(order == list(range(4)), "Initial array reordered")
    at_start = d["cases"][0]["rows"]
    baseline = ref["cases"][0]["rows"]
    check(not set(tasks).intersection(t[1] for t in d["tails"]), "Final block used at initialization")
    check(all(r["n"] == 1 and len(r["top"]) == 6 for r in at_start), "Bad ranking")
    same_top = sum(a["top"] == b["top"] for a, b in zip(at_start, baseline, strict=True))
    normal = [0]*4
    elapsed = 0
    forced, rows, timing = 0, 0, 0
    for x, y in zip(ref["cases"], d["cases"], strict=True):
        if y["group"] == "normal":
            elapsed += y["ms"]
            timing += y["ms"] < x["ms"]
        for i, (a, b) in enumerate(zip(x["rows"], y["rows"], strict=True)):
            check(a["input"] == b["input"] and a["n"] == b["n"], "Changed request")
            equal = a["output"] == b["output"]
            if y["group"] == "normal":
                normal[i] += equal
                rows += 1
            if y["group"] == "forced":
                forced += equal
    check(forced == rows == 32, "Missing negative controls")
    return dict(order=order, first=[r["top"][0][0] for r in at_start], same_top=same_top,
                same_normal=normal, normal_s=round(elapsed/1000, 3), faster=timing)


def report():
    result = {}
    for mode in ("mixed", "repeat", "array", "pinned"):
        _, ref = load(mode, 0)
        for t in (0, 2, 3):
            name, sample = load(mode, t)
            result[name] = score(mode, t, sample, ref)
    for t in (0, 2, 3):
        _, a = load("mixed", t)
        _, b = load("repeat", t)
        driver["compare"]([a, b])
        for d in (a, b):
            check(d["threshold"] == t and d["files"] == a["files"], "Changed build or threshold")
        pairs = [(r, s) for x, y in zip(a["cases"], b["cases"], strict=True) if x["group"] == "normal"
                 for r, s in zip(x["rows"], y["rows"], strict=True)]
        result[f"u4-repeat-{t}"]["same_rerun"] = sum(r["output"] == s["output"] for r, s in pairs)
    return result


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))

"""Compare mixed admissions after changing one synthetic input or its storage."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from scripts import admission
from scripts.compare import BATCH_SWITCHES, check


MODES = ("repeat", "a0", "a1", "a2", "a3", "old", "hold", "hold-a3")


def read(tag):
    return json.loads((HERE/(tag+".json")).read_bytes())


def rows(source):
    for step in source["cases"]:
        for i, r in enumerate(step["rows"]):
            yield (step["step"], 3 if step["step"] == "fresh" else i), r


def validate(d, reference, mode, off):
    check(mode in MODES and d["slots"] == reference["slots"] == 4, "Wrong experiment")
    check(d["runtime"] == reference["runtime"] == "1.1.0-rc.6"
          and d["files"] == reference["files"], "Changed build")
    check(d["target"] == reference["target"] == "spellbreak", "Changed model")
    check(d["keep_idle"] is mode.startswith("hold"), "Wrong idle control")
    check(d["no_queue_reuse"] is off, "Wrong queue control")
    for k in BATCH_SWITCHES:
        if k != "no_queue_reuse":
            check(d[k] is (mode == "old" and k in ("no_batch_attention", "no_batch_gemm")), "Changed batch control")
    changed = int(mode[-1]) if mode[-1].isdigit() else None
    check(changed == d["change_slot"], "Wrong changed history")
    admission.verify(d)
    admission.verify(reference)
    for (key, x), (other, y) in zip(rows(reference), rows(d), strict=True):
        check(key == other and x["cached"]+x["prompt"] == y["cached"]+y["prompt"], "Schedule changed")
        check((x["input"] != y["input"]) == (key[1] == changed), "Unexpected input change")


def compare(a, b):
    """Track slot changes separately from substitutions of actual inputs."""
    pairs = []
    for (k, x), (p, y) in zip(rows(a), rows(b), strict=True):
        check(k == p, "Mismatched steps")
        if x["input"] == y["input"]:
            pairs.append((x, y))
    matched = [(x, y) for x, y in pairs if (x["slot"], x["cached"], x["prompt"])
               == (y["slot"], y["cached"], y["prompt"])]
    return [len(pairs), len(matched), sum(x["output"] == y["output"] for x, y in matched),
            sum(x["top"] == y["top"] for x, y in matched)]


def detail(d):
    batch = {item["step"]: item["rows"] for item in d["cases"]}
    r = batch["replay"][2]
    check(r["input"] == batch["edit"][2]["input"], "Replay input changed")
    return dict(slots=[x["slot"] for x in batch["return"]], source=r["input"][:12],
                physical=r["slot"], cached=r["cached"], previous=batch["edit"][2]["top"][0][0],
                token=r["top"][0][0], gap=round(r["top"][0][1] - r["top"][1][1], 6),
                saves=d["cache"]["saves"], restores=d["cache"]["restores"])


def report():
    results = {}
    for off in (True, False):
        ref = read("rc6-admit4" + ("-off" if off else ""))
        suffix = "-off" if off else "-on"
        check(ref["no_queue_reuse"] is off, "Wrong reference")
        for mode in MODES:
            name = mode + suffix
            d = read("rc6-layout-" + name)
            base = read("rc6-layout-hold" + suffix) if mode == "hold-a3" else ref
            validate(d, base, mode, off)
            results[name] = dict(detail(d), matched=compare(base, d))
    effects = {mode: compare(read("rc6-layout-"+mode+"-off"), read("rc6-layout-"+mode+"-on"))
               for mode in MODES}
    return dict(rows=results, across=effects)


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))

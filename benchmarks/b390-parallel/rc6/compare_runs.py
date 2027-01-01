"""Recompute two launch orders from local, redacted resident replay records."""
import json
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from scripts import resident
from scripts.compare import check

# A column names one pair of runs with the order of launches reversed.
# Each name is relative to this folder. No model, network or logs are read.
GROUPS = {
    "one-1k": ("daily-single1", "single1", "dual1"),
    "one-4k": ("daily-single4", "single4", "dual4"),
    "one-8k": ("daily-single8", "single8", "dual8"),
    "one-16k": ("daily-single16", "single16", "dual16"),
    "one-32k": ("daily-single32", "single32", "one32"),
    "one-60k": ("daily-single60", "single60", "dual60"),
    "two-1k": ("base4-two1", "base5-two1", "two1"),
    "two-4k": ("base4-two4", "base5-two4", "two4"),
    "two-8k": ("base4-two8", "base5-two8", "two8"),
    "two-16k": ("base4-two16", "base5-two16", "two16"),
    "four-1k": ("base4-four1", "base5-four1", "four1"),
    "four-4k": ("base4-four4", "base5-four4", "four4"),
    "four-8k": ("base4-four8", "base5-four8", "four8"),
}


def load_series(column):
    return [json.loads((HERE/("rc6-"+column+suffix+".json")).read_bytes()) for suffix in ("", "-r")]


def timed(run):
    pairs = {}
    for b in run["cases"]:
        if b["turn"] >= 0:
            pairs.setdefault(b["turn"], {})[b["group"]] = b
    for turn in range(run["rounds"]):
        yield pairs[turn]["cold"], pairs[turn]["resume"]


def summarize(runs):
    check(len(runs) == 2, "Expected the two launch orders")
    a, b = runs
    for key in ("files", "runtime", "slots", "active", "length", "target", "ctx", "rounds"):
        check(a[key] == b[key], f"Different {key} across orders")
    check(len(a["active"]) == 1 and a["rounds"] == 3, "Unexpected active request schedule")
    n, = a["active"]
    phases = ("cold", "resume", "total")
    samples = {k: [] for k in phases}
    medians = []
    counts = []
    recomputed = []
    generated = proposed = accepted = 0
    for run in runs:
        for cold, warm in timed(run):
            counts.append(sum(r["prompt"] for r in cold["rows"]))
            for r in warm["rows"]:
                recomputed.append(r["prompt"])
                generated += r["n"]
                accepted += r["accepted"]
                proposed += r["proposed"]
            for label, t in zip(phases, (cold["ms"], warm["ms"], cold["ms"] + warm["ms"]), strict=True):
                samples[label].append(t)
        medians.append([round(median(samples[k][-3:]), 3) for k in phases])
    check(len(set(counts)) == 1 and generated == n*resident.BUDGET*6, "Different token budgets")
    ms = {k: round(median(v), 3) for k, v in samples.items()}
    peak = [round(d["gpu_process"]["peak"]["shared_bytes"]/2**30, 3) for d in runs]
    return dict(version=a["runtime"], slots=a["slots"], active=n, prompt=counts[0], generated=generated,
                replay_prompt=[min(recomputed), max(recomputed)],
                median_ms=ms, order_ms=medians, cold_tps=round(counts[0]*1000/median(samples["cold"]), 2),
                resume_tps=round(n*resident.BUDGET*1000/median(samples["resume"]), 2),
                accepted=accepted, proposed=proposed, peak_shared_gib=peak,
                free_mib=min(r["min_free_mib"] for r in runs))


def paired_range(baseline, changed):
    """Per-turn variation after validating both orders with compare_replays."""
    changes = {"cold": [], "resume": [], "total": []}
    for before, after in zip(baseline, changed, strict=True):
        for (c1, w1), (c2, w2) in zip(timed(before), timed(after), strict=True):
            for key, left, right in (("cold", c1["ms"], c2["ms"]), ("resume", w1["ms"], w2["ms"]),
                                     ("total", c1["ms"] + w1["ms"], c2["ms"] + w2["ms"])):
                changes[key].append(100 * (right / left - 1))
    out = {}
    for key, values in changes.items():
        check(len(values) == 6, "Expected three pairs at each of two starts")
        out[key] = dict(low=round(min(values), 2), high=round(max(values), 2),
                        faster=sum(x < 0 for x in values),
                        faster_twice=sum(x < 0 and y < 0 for x, y in zip(values[:3], values[3:], strict=True)),
                        slower_twice=sum(x > 0 and y > 0 for x, y in zip(values[:3], values[3:], strict=True)))
    return out


def compare(baseline, changed):
    # Validate every phase, the prompt hashes and the ranking of each
    # returned first token before comparing either launch order.
    resident.compare_replays([*baseline, *changed])
    a, b = map(summarize, (baseline, changed))
    def ratio(x, y):
        return round(100*(y/x - 1), 2)

    phases = ("cold", "resume", "total")
    orders = {k: [ratio(u[i], v[i]) for u, v in zip(a["order_ms"], b["order_ms"], strict=True)]
              for i, k in enumerate(phases)}
    pairs = [resident.compare_replays([x, y])[1] for x, y in zip(baseline, changed, strict=True)]
    same = {k: sum(p[k] for p in pairs)
            for k in ("same_first", "same_top6", "same_generation", "generated")}
    return dict(wall_change_pct={k: ratio(a["median_ms"][k], b["median_ms"][k]) for k in phases},
                order_change_pct=orders, paired=paired_range(baseline, changed), **same)


def group(columns):
    raw = {c: load_series(c) for c in columns}
    scores = {c: compare(raw[c], raw[columns[-1]]) for c in columns[:-1]}
    return dict(runs={c: summarize(d) for c, d in raw.items()}, relative_to=scores)


if __name__ == "__main__":
    print(json.dumps({k: group(v) for k, v in GROUPS.items()}, indent=2))

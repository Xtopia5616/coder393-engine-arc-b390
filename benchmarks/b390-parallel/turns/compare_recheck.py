"""Recompute matched client batches for the post-save admission test."""
import json
from pathlib import Path
import runpy
from statistics import median

ROOT = Path(__file__).resolve().parent
common = runpy.run_path(str(ROOT/"compare_recent.py"))
read, elapsed, check = (common[k] for k in ("read", "elapsed", "check"))
MODES = ("off", "0", "j0", "j4000", "20000", "j20000")


def trial(name, data=None):
    prefix, mode = name.rsplit("-", 1)
    check(mode in MODES, "Invalid mode")
    if data is None:
        data = read(name)
    check(data["no_recheck"] is (mode in ("0", "20000")), "Wrong recheck switch")
    check("same_connection" not in data, "Wrong HTTP protocol")
    equivalent = prefix + "-" + mode.removeprefix("j")
    prior = "20000" if mode == "j20000" else "0"
    after = data["dispatch"]["after"]
    check(isinstance(after, list) and all(type(n) is int and 0 < n <= data["slots"] for n in after),
          "Invalid pending count")
    check(not after or mode.startswith("j"), "Recheck disabled")
    stats = common["trial"](equivalent, data, read(prefix+"-"+prior), version="1.1.0-rc.5-recheck-j")
    return stats + [len(after), sum(after)]


def compare():
    results = {}
    for n in (2, 4):
        for length in (512, 4096):
            group = str(n)+"-"+str(length)+"-"
            baseline = read("qj"+group+"0")
            for mode in MODES:
                trials, times = [], []
                for prefix in ("qj", "qrj"):
                    tag = prefix + group + mode
                    data = read(tag)
                    common["batch_probe"].compare([baseline, data])
                    check(data["files"] == baseline["files"], "Different build")
                    trials.append(trial(tag, data))
                    times.extend(elapsed(data))
                prior = "20000" if mode == "j20000" else "0"
                ref = [t for p in ("qj", "qrj") for t in elapsed(read(p+group+prior))]
                check(len(times) == len(ref) == 60, "Missing timings")
                results[group+mode] = dict(
                    raw=trials, total=round(sum(times)/1000, 3), median=round(median(times), 3), p95=sorted(times)[56],
                    faster=sum(a < b for a, b in zip(times, ref, strict=True)),
                    paired=round(100*median(1-a/b for a, b in zip(times, ref, strict=True)), 2))
    return results


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2))

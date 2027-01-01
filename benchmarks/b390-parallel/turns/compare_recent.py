"""Check the independent-client K trials in both process orders."""
from pathlib import Path
import json
from statistics import median
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[2]))
from scripts import batch_probe
from scripts.compare import check


def read(name):
    return json.loads((ROOT/(name+".json")).read_bytes())


def elapsed(data):
    return [b["ms"] for b in data["cases"] if b["turn"] >= 0]


def trial(tag, data, ref, version="1.1.0-rc.5-window-k"):
    group, length, mode = tag.split("-")
    slots = int(group[-1])
    keep = group.startswith("ks")
    check(mode in ("off", "0", "4000", "20000"), "Wrong wait setting")
    wait = int(mode) if mode != "off" else 0
    check(data["runtime"] == version and data["files"] == ref["files"], "Wrong build")
    check(data["slots"] == slots and data["length"] == int(length) and data["rounds"] == 3, "Schedule")
    check(data["no_queue_reuse"] == (mode == "off") and data["arrival_us"] == wait, "Invalid options")
    check(data["fold"] == (length == "512") and data["separate"], "Combined arrays or changed folding")
    check(data["pattern"] == "code" and data["checkpoints"] == 6 and data["min_free_mib"] >= 256,
          "Wrong prompt pattern, checkpoints or RAM")
    check(not data["dense_kv"] and not data["keep_idle"] and not data["no_batch_gemm"], "Wrong baseline")
    check(data.get("same_connection") == ([41 - int(length == "4096")]*slots if keep else None), "Connection changed")
    _, report = batch_probe.compare([ref, data])
    check(report["rows"] == report["same_slot"] == 41*slots, "Lost pinned history")
    time = elapsed(data)
    base = elapsed(ref)
    check(len(time) == 30, "Invalid count")
    trace = data["dispatch"]
    waits = trace["waits"]
    check(not waits or wait, "Unexpected wait")
    check(all(us >= 0 and wake in (0, 1) for us, wake in waits), "Bad wakeup")
    check(not trace["merged"] or data["fold"], "Unexpected fold")
    return [round(sum(time)/1000, 3), round(median(time), 3), sum(a < b for a, b in zip(time, base, strict=True)),
            trace["saves"], trace["restores"], trace["retained"], trace["merged"], len(waits),
            sum(flag for _, flag in waits), max((us for us, _ in waits), default=0),
            report["same_first"], report["same_top6"], report["rows"]]


def compare():
    trials = {}
    pairs = {}
    for n in (2, 4):
        for length in (512, 4096):
            common = read(f"k{n}-{length}-0")
            for connection in ("k", "ks"):
                suffix = f"{n}-{length}-"
                modes = ["off", "0", "20000"] if connection == "k" else ["0", "20000"]
                for mode in modes:
                    times, earlier, wins = [], [], 0
                    for order in ("", "r"):
                        prefix = connection + order + suffix
                        tag = prefix + mode
                        data, ref = read(tag), read(prefix+"0")
                        # Match controls across both client types and launch orders as well.
                        batch_probe.compare([common, data])
                        check(data["files"] == common["files"], "Different runtime")
                        row = trials[tag] = trial(tag, data, ref)
                        times.extend(elapsed(data))
                        earlier.append(row[0])
                        wins += row[2]
                    check(len(times) == 60, "Missing timed batches")
                    p95 = sorted(times)[56]  # nearest rank, ceil(0.95 * 60)
                    pairs[connection+suffix+mode] = earlier + [
                        round(sum(times)/1000, 3), round(median(times), 3), wins, p95]
    return dict(trials=trials, pairs=pairs)


def compare_local():
    """Use the same K program with only the local opener changed."""
    pairs, trials = {}, {}
    for n in (2, 4):
        for length in (512, 4096):
            common = read(f"k{n}-{length}-0")
            for mode in ("off", "0", "4000", "20000"):
                times, totals, faster = [], [], 0
                for series in ("h", "hr"):
                    prefix = f"{series}{n}-{length}-"
                    tag = prefix+mode
                    data, ref = read(tag), read(prefix+"0")
                    batch_probe.compare([common, data])
                    check(data["files"] == common["files"], "Different runtime")
                    row = trials[tag] = trial(tag, data, ref)
                    times.extend(elapsed(data))
                    totals.append(row[0])
                    faster += row[2]
                check(len(times) == 60, "Missing timed batches")
                pairs[f"h{n}-{length}-{mode}"] = totals + [round(sum(times)/1000, 3),
                                                          round(median(times), 3), faster, sorted(times)[56]]
    return dict(trials=trials, pairs=pairs)


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2))

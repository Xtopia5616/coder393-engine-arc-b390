"""Measure HTTP client construction without connecting to a host or starting a model."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import platform
from statistics import median
import sys
from threading import Barrier
from time import perf_counter_ns
from urllib.request import HTTPSHandler, ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from launcher.ram_guard import monitor
from scripts.compare import check, check_idle
from scripts.probe_slots import local_opener

COUNT = 12
FACTORIES = {"standard": lambda: build_opener(ProxyHandler({})), "https": HTTPSHandler, "local": local_opener}


def sample(concurrency, make):
    def worker():
        gate.wait()
        start = perf_counter_ns()
        client = make()
        end = perf_counter_ns()
        check(client is not None, "Missing HTTP client")
        return start, end
    gate = Barrier(concurrency, timeout=20)
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        spans = [pool.submit(worker) for _ in range(concurrency)]
        starts, ends = zip(*(v.result(timeout=30) for v in spans))
    return (max(ends)-min(starts))/1e6


def schedule():
    for repeat in range(-1, COUNT):
        for width in (1, 2, 4):
            order = list(FACTORIES)
            if repeat % 2:
                order.reverse()
            for kind in order:
                yield repeat, width, kind


def summarize(d):
    times = {}
    for r, (turn, width, name) in zip(d["measurements"], schedule(), strict=True):
        check(r[:3] == [turn, width, name] and 0 < r[3] < 30000, "Incorrect client trial")
        if turn >= 0:
            times.setdefault(str(width), {}).setdefault(name, []).append(r[3])
    return {n: {k: round(median(v), 4) for k, v in group.items()} for n, group in times.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--out", type=Path)
    g.add_argument("--check", type=Path)
    a = parser.parse_args()
    if a.check:
        d = json.loads(a.check.read_bytes())
        check(d["summary"] == summarize(d) and d["complete"], "Client timings changed")
    else:
        check_idle()
        d = dict(system=platform.system(), python=platform.python_version(), measurements=[])
        with monitor(stats=d) as guard:
            for turn, n, kind in schedule():
                guard()
                d["measurements"].append([turn, n, kind, sample(n, FACTORIES[kind])])
                guard()
        d["summary"] = summarize(d)
        d["complete"] = True
        with a.out.open("x", encoding="utf8", newline="\n") as f:
            json.dump(d, f, indent=1, allow_nan=False)
            f.write("\n")
    print(json.dumps(d["summary"], indent=2))


if __name__ == "__main__":
    main()

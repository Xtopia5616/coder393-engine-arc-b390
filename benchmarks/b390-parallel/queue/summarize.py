"""Recompute CPU-only result queue timings. No models or sockets are used."""
from pathlib import Path
import json
import math
from statistics import median

HERE = Path(__file__).resolve().parent
VARIANTS = ("old", "plain", "8", "16")
LOADS = ("held2", "round1", "round4", "burst4", "round16", "burst16", "same16")
SECOND = ("locked16", "open16", "locked17", "open17")


def summarize(data, second=False):
    variants = SECOND if second else VARIANTS
    keys = LOADS[:-1] + ("by16x16", "by17x16") if second else LOADS
    if len(data["trials"]) != 32 or data["min_free_mib"] < 256:
        raise ValueError("Incomplete study")
    rows = {v: {key: [] for key in keys} for v in variants}
    for i, row in enumerate(data["trials"]):
        step, pos = divmod(i, len(variants))
        index = 3-pos if step % 2 else pos
        expected = variants[(index + step//2) % 4]
        if row["repeat"] != step or row["variant"] != expected or set(row["data"]) != set(keys):
            raise ValueError("Wrong run order or workload")
        for key, values in row["data"].items():
            elapsed, cpu = values
            if not all(type(t) in (float, int) and math.isfinite(t) and t >= 0 for t in (elapsed, cpu)):
                raise ValueError("Invalid timing")
            if elapsed <= 0 or (key == "held2" and elapsed < 390):
                raise ValueError("Incomplete handoff")
            rows[expected][key].append(values)
    return {v: {name: [round(median(c), 3) for c in zip(*times)] for name, times in loads.items()}
            for v, loads in rows.items()}


def report():
    return summarize(json.loads((HERE/"timings.json").read_bytes()))


def strides():
    return summarize(json.loads((HERE/"strides.json").read_bytes()), second=True)


if __name__ == "__main__":
    print(json.dumps(dict(initial=report(), strides=strides()), indent=2))

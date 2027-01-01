"""Recompute wait events when a burst returns to one active user."""
import json
from pathlib import Path
import unittest

from scripts.warm_switch import verify

ROOT = Path(__file__).resolve().parents[1] / "benchmarks/b390-parallel"
EXPECTED = {
    "w2-solo-0": (0, 387.514, 436.957, 404.317, 401.086, 0, 0, 0, 49, 49),
    "w2-solo-1500": (1500, 389.948, 446.34, 417.882, 395.204, 10, 12398.5, 15799, 49, 49),
    "w2-solo-4000": (4000, 383.884, 435.697, 433.797, 393.029, 10, 14413, 14996, 49, 49),
    "w4-solo-0": (0, 389.267, 562.828, 429.556, 398.982, 0, 0, 0, 69, 69),
    "w4-solo-1500": (1500, 383.909, 577.943, 440.01, 390.588, 10, 10989.5, 14808, 69, 69),
    "w4-solo-4000": (4000, 390.031, 583.756, 452.899, 402.802, 10, 14592, 17395, 69, 69),
    "k2-solo-0": (0, 383.673, 448.899, 417.191, 400.15, 0, 0, 0, 49, 49),
    "k2-solo-20000": (20000, 390.108, 448.976, 439.813, 389.084, 10, 30019, 34039, 49, 49),
    "k4-solo-0": (0, 385.221, 552.819, 423.579, 392.072, 0, 0, 0, 69, 69),
    "k4-solo-20000": (20000, 390.678, 597.062, 456.252, 398.143, 10, 30216.5, 33954, 69, 69),
    "h2-solo-0": (0, 322.729, 364.618, 342.258, 335.219, 0, 0, 0, 49, 49),
    "h2-solo-4000": (4000, 325.901, 371.33, 354.912, 331.265, 10, 14856.5, 15227, 49, 49),
    "h2-solo-20000": (20000, 327.268, 370.181, 375.592, 325.74, 10, 30104, 30744, 49, 49),
    "h4-solo-0": (0, 323.454, 510.588, 364.259, 337.246, 0, 0, 0, 69, 69),
    "h4-solo-4000": (4000, 329.984, 497.875, 365.99, 331.025, 10, 14111, 20034, 69, 69),
    "h4-solo-20000": (20000, 323.537, 507.057, 387.677, 330.483, 10, 30567.5, 33619, 69, 69),
    "rc6-compare-switch-2": (0, 326.934, 244.717, 343.311, 331.409, 0, 0, 0, 49, 49),
    "rc6-switch-2": (20000, 327.315, 253.404, 371.423, 333.137, 10, 30355, 31334, 49, 49),
    "rc6-compare-switch-4": (0, 332.369, 306.076, 362.682, 331.233, 0, 0, 0, 69, 69),
    "rc6-switch-4": (20000, 326.509, 303.899, 397.472, 332.196, 9, 30074, 31498, 69, 69),
}


def read(name):
    folder = "turns" if name.startswith(("w", "k", "h")) else "rc6"
    return json.loads((ROOT / folder / (name + ".json")).read_bytes())


def flatten(d):
    return [r for b in d["cases"] for r in b["rows"]]


class SoloClient(unittest.TestCase):
    def test_waits(self):
        for tag, expected in EXPECTED.items():
            with self.subTest(tag=tag):
                trial = read(tag)
                slots = trial["slots"]
                name = f"{tag[0]}{slots}-solo-0" if tag.startswith(("w", "k", "h")) else f"rc6-compare-switch-{slots}"
                baseline = read(name)
                self.assertEqual(trial["files"], baseline["files"])
                summary = verify(trial)
                self.assertEqual(summary, trial["summary"])
                result = [trial["arrival_us"]]
                result.extend(summary[k]["median"] for k in ("solo", "all", "leave", "again"))
                result.extend(summary["leave"][k] for k in ("events", "delay_us", "max_us"))
                matches = list(zip(flatten(baseline), flatten(trial), strict=True))
                for x, y in matches:
                    self.assertEqual(x["input"], y["input"])
                    self.assertEqual(x["prompt"], y["prompt"])
                result.extend((sum(x["output"] == y["output"] for x, y in matches), len(matches)))
                self.assertEqual(tuple(result), expected)
                for step, values in summary.items():
                    if step != "leave":
                        self.assertEqual(values["events"], 0)

"""Verify real HTTP queue saturation, cancellation and capacity recovery."""
from copy import deepcopy
import json
from pathlib import Path
import runpy
import unittest

ROOT = Path(__file__).resolve().parents[1] / "benchmarks/b390-parallel"
PROBE = runpy.run_path(str(ROOT / "turns/interruptions.py"))


def read(tag):
    path = ROOT / ("rc6" if tag.startswith("rc6-") else "turns") / (tag + ".json")
    return json.loads(path.read_bytes())


class QueueRecovery(unittest.TestCase):
    def test_timing_and_affinity(self):
        ids = {}
        results = {
            "m-interrupt-2-off": (12559.5, 291.84, 731.92, 2595, 44),
            "m-interrupt-2-on": (15101.23, 75.16, 180.86, 2108.55, 44),
            "m-interrupt-4-off": (17276.41, 571.23, 761.4, 3251.6, 92),
            "m-interrupt-4-on": (18513.24, 77.12, 223.36, 2448.29, 92),
            "mr-interrupt-2-off": (13931.2, 415.88, 751.77, 2584.12, 44),
            "mr-interrupt-2-on": (13305.36, 68.25, 287.37, 2229.75, 44),
            "mr-interrupt-4-off": (17737.37, 626.39, 533.18, 2857.65, 92),
            "mr-interrupt-4-on": (16067.97, 112.04, 192.26, 2620.06, 92),
            "rc6-interrupt-2-on": (14371.64, 80.98, 128.28, 1848.13, 44),
            "rc6-interrupt-4-on": (17212.99, 37.24, 228.8, 2284.22, 92),
        }
        for tag, values in results.items():
            with self.subTest(tag=tag):
                d = read(tag)
                self.assertTrue(d["complete"])
                self.assertGreaterEqual(d["min_free_mib"], 256)
                self.assertEqual(d["ctx"] * d["slots"], 131072)
                self.assertEqual(d["slots"], int(tag.split("-")[-2]))
                self.assertEqual(d["off"], tag.endswith("-off"))
                version = "1.1.0-rc.6" if tag.startswith("rc6-") else "1.1.0-rc.5-cancel-m"
                self.assertEqual(version, d["runtime"])
                self.assertEqual(d["files"], ids.setdefault(version, d["files"]))
                self.assertEqual(len(d["files"]), 9)
                s = PROBE["summarize"](d)
                self.assertEqual(s, d["summary"])
                self.assertEqual((s["control"]["batch"], s["waiting"]["ms"], s["running"]["ms"],
                                  s["running"]["next"], sum(k["count"] for k in s.values())), values)
                self.assertEqual(values[-1], 4*(6*d["slots"]-1))

    def test_wrong_evidence_rejected(self):
        d = read("m-interrupt-4-on")
        def reject(mutate):
            sample = deepcopy(d)
            mutate(sample["trials"])
            with self.assertRaises(ValueError):
                PROBE["summarize"](sample)

        reject(lambda t: t[0]["rows"].pop())
        reject(lambda t: t[0]["rows"][1].update(slot=0))
        reject(lambda t: t[1].update(cancel_log=0))
        reject(lambda t: t[1]["rows"][-1].update(n=1))
        reject(lambda t: t[1]["rows"][0].update(echo=t[1]["rows"][1]["echo"]))
        reject(lambda t: t[2].update(seen=t[2]["close"] - 1))
        reject(lambda t: t[2]["rows"][0].update(end=t[2]["seen"]))
        reject(lambda t: t[2]["history"].pop())
        reject(lambda t: t[3].update(queued=0))
        reject(lambda t: t.pop())

    def test_matched_work(self):
        expected = {
            "m-interrupt-2": (16, 9, 0, 15.02, 12559.5, 15101.23, None),
            "m-interrupt-4": (32, 12, 0, 7.25, 17276.41, 18513.24, None),
            "mr-interrupt-4": (32, 10, 4, -8.3, 17737.37, 16067.97, None),
            "mr-interrupt-2": (16, 7, 2, -0.23, 13931.2, 13305.36, None),
            "p-pressure-2": (16, 16, 2, 0.56, 10078.96, 10135.16, 9),
            "p-pressure-4": (32, 32, 2, 4.55, 12295.88, 12585.55, 13),
            "pr-pressure-2": (16, 16, 1, 0.56, 9627.19, 9689.2, 14),
            "pr-pressure-4": (32, 32, 2, -1.74, 12582.68, 12294.78, 16),
        }
        runtime = read("m-interrupt-2-on")["files"]
        for name, stats in expected.items():
            with self.subTest(pair=name):
                a, b = read(name + "-off"), read(name + "-on")
                for d in (a, b):
                    self.assertEqual(d["files"], runtime)
                    self.assertGreaterEqual(d["min_free_mib"], 256)
                    self.assertEqual(d["runtime"], "1.1.0-rc.5-cancel-m")
                    self.assertEqual(d["ctx"]*d["slots"], 131072)
                    self.assertEqual(d["slots"], int(name[-1]))
                s = PROBE["compare_controls"](a, b)
                self.assertEqual((s["count"], s["same"], s["faster"], s["delta_pct"],
                                  *s["ms"], s.get("counts_equal")), stats)

    def test_fixed_id_controls(self):
        left, right = read("pr-pressure-4-off"), read("pr-pressure-4-on")
        for field, value in [("ids", "wrong"), ("output", "other"), ("forced", -1),
                             ("cached", 8), ("accepted", -1), ("end", 0)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                copy = deepcopy(left)
                copy["trials"][1]["rows"][0][field] = value
                PROBE["pressure"](copy)
        with self.assertRaises(ValueError):
            PROBE["compare_controls"](right, left)
        with self.assertRaises(ValueError):
            PROBE["compare_controls"](left, read("mr-interrupt-4-on"))
        with self.assertRaises(ValueError):
            left["trials"].pop(0)
            PROBE["pressure"](left)

    def test_eight_disconnects_per_profile(self):
        from statistics import median
        expected = {
            "2-on": ([73.3,15.18,105.72], [245.5,96.84,327.72], [2159.8,1311.15,2551.1]),
            "2-off": ([333.44,118.1,929.47], [731.92,315.5,1246.18], [2595,1580.72,3428.09]),
            "4-on": ([97.57,55.04,118.17], [219.92,105.29,300.8], [2620.06,1636.84,3396.88]),
            "4-off": ([626.39,18.48,997.23], [653.74,128.68,1155.97], [2930.71,1923.95,3899.67]),
        }

        def stats(numbers):
            self.assertEqual(len(numbers), 8)
            return [round(f(numbers), 2) for f in (median, min, max)]

        for pair, target in expected.items():
            samples = [t for k in ("m", "mr") for t in read(f"{k}-interrupt-{pair}")["trials"]]
            observed = [stats([t["seen"]-t["close"] for t in samples if t["mode"] == group])
                        for group in ("waiting", "running")]
            observed.append(stats([r["end"]-t["close"] for t in samples if t["mode"] == "running"
                                   for r in t["rows"] if r["role"] == "next" and r["slot"] == t["victim"]]))
            self.assertEqual(tuple(observed), target)

    def test_all_fixed_batches(self):
        for slots, counts in [(2, (78.29, 78.74, 4)), (4, (99.51, 100.23, 1))]:
            old, new, matched = 0, 0, 0
            for k in ("p", "pr"):
                a, b = [read(f"{k}-pressure-{slots}-{v}") for v in ("off", "on")]
                for x, y in zip(a["trials"][1:], b["trials"][1:], strict=True):
                    old += max(r["end"] for r in x["rows"])
                    new += max(r["end"] for r in y["rows"])
                    matched += all((r["draft"], r["accepted"]) == (s["draft"], s["accepted"])
                                   for r, s in zip(x["rows"], y["rows"], strict=True))
            self.assertEqual((round(old/1000, 2), round(new/1000, 2), matched), counts)

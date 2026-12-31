"""Recompute matched in-process matrix timings under both selector orders."""
import json
from pathlib import Path
import runpy
from statistics import median
import unittest

ROOT = Path(__file__).resolve().parents[1] / "benchmarks" / "b390-parallel"
DATA = ROOT / "gemm"
probe = runpy.run_path(str(DATA / "crossover.py"))


def read(path):
    return json.loads(path.read_bytes())


class PairedLibrary(unittest.TestCase):
    def test_instrumentation_scope(self):
        base = read(ROOT / "rc5" / "rc5-resident.json")["files"]
        files = read(DATA / "pair-shape2-0.json")["files"]
        self.assertEqual(base.keys(), files.keys())
        self.assertEqual({f for f in files if base[f] != files[f]}, {"ggml-vulkan.dll"})
        paths = list(DATA.glob("pair-*.json"))
        self.assertEqual(len(paths), 8)
        for path in paths:
            d = read(path)
            self.assertEqual(d["files"], files)
            self.assertEqual(d["runtime"], "1.1.0-rc.5-pair-r")
            self.assertTrue(d["keep_idle"])
            self.assertEqual(d["generate"], "reply" in path.stem)
            self.assertEqual(d["reverse"], path.stem.endswith("-1"))
            self.assertEqual(d["checkpoints"], 6 if d["generate"] else 0)
            self.assertTrue(d["complete"])
            self.assertGreaterEqual(d["min_free_mib"], 256)

    def test_matched_measurements(self):
        for n, kind, label, expected in (
            (2, "shape", "control", (16, 356.007, 367.8, -8.775, 7, 32, 32, 32, 32)),
            (2, "shape", "narrow", (16, 323.852, 319.211, 0.31, 8, 32, 32, 32, 32)),
            (2, "shape", "wide", (48, 358.728, 335.388, 19.354, 42, 96, 96, 96, 96)),
            (4, "shape", "control", (16, 378.736, 375.567, -3.409, 6, 64, 64, 64, 64)),
            (4, "shape", "narrow", (16, 355.135, 356.653, -0.289, 8, 64, 64, 64, 64)),
            (4, "shape", "wide", (48, 391.635, 364.548, 25.477, 41, 192, 192, 192, 192)),
            (2, "reply", "generation", (8, 3227.835, 3160.329, 66.57, 8, 16, 16, 16, -1)),
            (4, "reply", "generation", (8, 5041.625, 4974.438, 132.274, 4, 32, 32, 32, -1)),
        ):
            with self.subTest(slots=n, kind=kind, label=label):
                runs = [read(DATA / f"pair-{kind}{n}-{i}.json") for i in range(2)]
                comparison = probe["paired"](*runs)
                self.assertEqual(comparison, probe["paired"](*runs[::-1]))
                s = comparison[label]
                self.assertEqual((s["pairs"], s["old"], s["new"], s["saved"], s["wins"],
                                  s["rows"], s["same_output"], s["same_prompt"], s.get("same_top6", -1)),
                                 expected)

    def test_alternating_neighbours_with_same_generation_work(self):
        for n, expected in (
                (2, [[[3230.968,3164.483],[3226.107,3156.073]],74.858,8,2.33]),
                (4, [[[4927.288,4778.91],[5195.451,5042.449]],144.974,8,2.86]),
        ):
            diffs, ratios, runs = [], [], []
            for index in range(2):
                d = read(DATA / f"pair-reply{n}-{index}.json")
                rows = d["cases"][2:]
                keys = ("input", "slot", "prompt", "output", "proposed", "accepted")
                signatures = {tuple(tuple(r[k] for k in keys) for r in case["rows"]) for case in rows}
                self.assertEqual(len(signatures), 1)
                for a, b in zip(rows[::2], rows[1::2], strict=True):
                    old, new = (b, a) if a["selected"] else (a, b)
                    self.assertFalse(old["selected"])
                    self.assertTrue(new["selected"])
                    diffs.append(old["ms"] - new["ms"])
                    ratios.append(100 * (1 - new["ms"]/old["ms"]))
                runs.append([round(median(c["ms"] for c in rows if c["selected"] == v), 3)
                             for v in (False, True)])
            self.assertEqual([runs, round(median(diffs), 3), sum(d > 0 for d in diffs),
                              round(median(ratios), 2)], expected)

"""Recompute paired Q4_K and disjoint-mask results, including negative controls."""
import json
from pathlib import Path
import runpy
from statistics import median
import unittest

ROOT = Path(__file__).resolve().parents[1] / "benchmarks/b390-parallel"
DATA = ROOT / "gemm"
DRIVERS = {
    "x": "q4",
    "y": "mask",
    "z": "long",
}
compare = {k: runpy.run_path(str(DATA / f"crossover_{v}.py"))["paired"] for k, v in DRIVERS.items()}


def read(name):
    return json.loads((DATA / (name + ".json")).read_bytes())


def runs(name):
    return [read(f"{name}-{i}") for i in range(2)]


class CrossoverDetails(unittest.TestCase):
    def test_only_vulkan_changed(self):
        original = json.loads((ROOT / "rc5/rc5-resident.json").read_bytes())["files"]
        for label, expected in {"x":6,"y":8,"z":16}.items():
            with self.subTest(label=label):
                paths = sorted(p for p in DATA.glob(label + "-*.json") if "-ranks" not in p.stem)
                self.assertEqual(len(paths), expected)
                trial = read(paths[0].stem)["files"]
                self.assertEqual(original.keys(), trial.keys())
                self.assertEqual({k for k in original if trial[k] != original[k]}, {"ggml-vulkan.dll"})
                for p in paths:
                    d = read(p.stem)
                    self.assertEqual(d["files"], trial)
                    self.assertEqual(d["runtime"], "1.1.0-rc.5-pair-" + label)
                    self.assertEqual(d["generate"], "reply" in p.stem)
                    self.assertEqual(d["reverse"], p.stem.endswith("-1"))
                    self.assertEqual(d["checkpoints"], 6 if d["generate"] else 0)
                    self.assertTrue(d["keep_idle"])
                    self.assertGreaterEqual(d["min_free_mib"], 256)

    def test_exact_pairs(self):
        for stem, label, expected in (
            ("x-shape4", "control", (16, 381.75, 377.868, -7.731, 6, 64, 64, 64, 64, -1.99, 0)),
            ("x-shape4", "narrow", (16, 339.851, 346.413, 1.463, 9, 64, 64, 64, 64, 0.42, 0)),
            ("x-shape4", "wide", (48, 370.117, 366.813, 6.553, 27, 192, 192, 192, 192, 1.75, 96)),
            ("x-reply4", "generation", (8, 4850.55, 4737.146, 84.767, 6, 32, 32, 32, -1, 1.73, 16)),
            ("x-shape2", "control", (16, 373.189, 373.438, 1.369, 9, 32, 32, 32, 32, 0.32, 0)),
            ("x-shape2", "narrow", (16, 312.693, 313.162, -0.75, 7, 32, 32, 32, 32, -0.24, 0)),
            ("x-shape2", "wide", (48, 335.822, 331.762, 2.805, 27, 96, 96, 96, 96, 0.83, 96)),
            ("y-reply4-8", "generation", (8, 5039.179, 4909.712, 149.322, 8, 32, 32, 32, -1, 2.96, 16)),
            ("y-reply2-16", "generation", (8, 3281.765, 3225.437, 63.45, 4, 16, 16, 16, -1, 1.9, 16)),
            ("y-reply4-4", "generation", (8, 4803.591, 4714.818, 83.904, 8, 32, 32, 32, -1, 1.74, 16)),
            ("y-reply2-4", "generation", (8, 3134.971, 3118.7, 16.358, 6, 16, 16, 16, -1, 0.52, 16)),
            ("z-reply4-8", "generation", (8, 5044.288, 4862.136, 180.091, 8, 32, 32, 32, -1, 3.58, 16)),
            ("z-reply2-16", "generation", (8, 3325.512, 3254.438, 67.91, 8, 16, 16, 16, -1, 2.05, 16)),
            ("z-reply4-4", "generation", (8, 4833.171, 4748.633, 96.197, 7, 32, 32, 32, -1, 1.97, 16)),
            ("z-reply2-4", "generation", (8, 3181.49, 3143.144, 38.346, 7, 16, 16, 16, -1, 1.21, 16)),
            ("z-reply4-16", "generation", (8, 5139.66, 4857.823, 298.691, 8, 32, 32, 32, -1, 5.79, 16)),
            ("z-reply2-32", "generation", (8, 3138.979, 3027.691, 124.92, 7, 16, 16, 16, -1, 3.97, 16)),
            ("z-reply4-24", "generation", (8, 6843.405, 5790.389, 1059.355, 8, 32, 24, 32, -1, 15.49, 16)),
            ("z-reply2-48", "generation", (8, 3609.475, 3463.173, 137.716, 8, 16, 16, 16, -1, 3.82, 16)),
        ):
            with self.subTest(stem=stem, label=label):
                a, b = runs(stem)
                summarise = compare[stem[0]]
                s = summarise(a, b)[label]
                self.assertEqual(s, summarise(b, a)[label])
                widths = {"generation": (0,), "narrow": (14, 16), "control": (8, 33),
                          "wide": (17, 20, 24, 28, 31, 32)}[label]
                savings, hits = [], 0
                for x, y in zip(a["cases"], b["cases"], strict=True):
                    if x["turn"] < 0 or x.get("width", 0) not in widths:
                        continue
                    old, new = (y, x) if x["selected"] else (x, y)
                    hits += len(x["hits"]) + len(y["hits"])
                    savings.append(100 * (1 - new["ms"]/old["ms"]))
                self.assertEqual((s["pairs"], s["old"], s["new"], s["saved"], s["wins"],
                                  s["rows"], s["same_output"], s["same_prompt"], s.get("same_top6", -1),
                                  round(median(savings), 2), hits), expected)

    def test_neighbours(self):
        for stem, expected in (
            ("x-reply4", [[[4855.04,4772.255],[4764.941,4716.677]],69.88,7,1.45,8,8,2]),
            ("y-reply4-8", [[[4983.138,4896.541],[5091.025,4923.306]],132.559,8,2.66,8,8,2]),
            ("y-reply2-16", [[[3329.748,3270.275],[3234.903,3165.849]],63.947,8,1.93,8,8,2]),
            ("y-reply4-4", [[[4803.591,4738.115],[4808.925,4694.882]],89.997,7,1.87,8,8,2]),
            ("y-reply2-4", [[[3136.64,3110.466],[3134.224,3121.243]],11.676,6,0.37,8,8,2]),
            ("z-reply4-8", [[[5051.79,4894.015],[5030.735,4825.747]],176.101,8,3.5,8,8,2]),
            ("z-reply2-16", [[[3310.278,3250.7],[3348.064,3265.825]],80.863,8,2.43,8,8,2]),
            ("z-reply4-4", [[[4800.809,4731.829],[4860.756,4760.078]],112.956,7,2.34,8,8,2]),
            ("z-reply2-4", [[[3181.49,3138.39],[3184.184,3143.144]],39.215,8,1.23,8,8,2]),
            ("z-reply4-16", [[[5114.229,4818.014],[5158.718,4899.779]],289.99,8,5.65,8,8,2]),
            ("z-reply2-32", [[[3111.633,2966.947],[3206.304,3079.852]],125.345,8,3.97,8,8,2]),
            ("z-reply4-24", [[[6894.948,5802.247],[6813.275,5769.654]],1041.334,8,15.3,0,8,0]),
            ("z-reply2-48", [[[3594.296,3405.216],[3668.279,3482.412]],185.508,8,5.15,8,8,2]),
        ):
            with self.subTest(stem=stem):
                diff, ratios, local = [], [], []
                count = matched = constant = 0
                keys = ("input", "output", "slot", "prompt", "accepted", "proposed")

                def work(batch):
                    return tuple(tuple(r[k] for k in keys) for r in batch["rows"])

                for d in runs(stem):
                    rows = d["cases"][2:]
                    constant += len(set(map(work, rows))) == 1
                    for a, b in zip(rows[::2], rows[1::2], strict=True):
                        self.assertNotEqual(a["selected"], b["selected"])
                        old, new = (b, a) if a["selected"] else (a, b)
                        matched += work(old) == work(new)
                        diff.append(old["ms"] - new["ms"])
                        ratios.append(100 * (1 - new["ms"]/old["ms"]))
                        count += 1
                    local.append([round(median(c["ms"] for c in rows if c["selected"] == v), 3)
                                  for v in (False, True)])
                self.assertEqual([local, round(median(diff), 3), sum(t > 0 for t in diff),
                                  round(median(ratios), 2), matched, count, constant], expected)

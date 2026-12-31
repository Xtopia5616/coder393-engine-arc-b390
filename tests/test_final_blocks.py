"""Check complete tail schedules, candidate counts, budgets and model outputs."""
import json
from pathlib import Path
import runpy
import unittest

ROOT = Path(__file__).resolve().parents[1] / "benchmarks" / "b390-parallel" / "turns"
PLAIN = runpy.run_path(str(ROOT / "tail_limits.py"))
# Total seconds, median ms, outputs, matches, accepted, proposed, padded blocks, discarded candidates.
EXPECTED = {
    "tail2-mixed-0": (22.864, 1461.19, 32, 32, 183, 304, 0, 0),
    "tail2-mixed-2": (23.084, 1386.75, 32, 32, 195, 396, 54, 177),
    "tail4-mixed-0": (30.732, 1820.34, 64, 64, 189, 482, 0, 0),
    "tail4-mixed-2": (31.304, 1901.52, 64, 60, 229, 698, 118, 388),
    "tail2-short-0": (24.806, 1190.18, 44, 44, 196, 396, 0, 0),
    "tail2-short-2": (21.589, 973.85, 44, 44, 250, 484, 59, 181),
    "tail2-short-3": (21.397, 945.09, 44, 44, 244, 474, 48, 126),
    "tail4-short-0": (28.758, 1467.09, 88, 88, 348, 968, 0, 0),
    "tail4-short-2": (26.702, 1162.95, 88, 82, 454, 1174, 135, 405),
    "tail4-short-3": (26.931, 1265.17, 88, 82, 440, 1150, 109, 275),
    "tail2-long-0": (22.285, 2749.25, 16, 16, 708, 988, 0, 0),
    "tail2-long-2": (21.074, 2577.44, 16, 16, 736, 1018, 13, 43),
    "tail2-long-3": (20.664, 2511.03, 16, 16, 734, 1016, 10, 28),
    "tail4-long-0": (33.444, 4464.57, 32, 32, 1400, 2209, 0, 0),
    "tail4-long-2": (32.02, 4207.02, 32, 32, 1426, 2240, 29, 101),
    "tail4-long-3": (32.416, 4229.05, 32, 32, 1419, 2223, 19, 51),
}


def get(tag):
    return json.loads((ROOT/(tag+".json")).read_bytes())


class FinalBlocks(unittest.TestCase):
    def test_reports(self):
        checked = set()
        old = get("ref-bytes2")["files"]
        gpu = get("code2-on")["files"]["ggml-vulkan.dll"]
        prefix, driver = "tail", PLAIN
        for slots in (2, 4):
            for mode in ("mixed", "short", "long"):
                group = [key for key in EXPECTED if key.startswith(f"{prefix}{slots}-{mode}-")]
                self.assertTrue(group and group[0].endswith("-0"))
                trials = [get(key) for key in group]
                stats = driver["compare"](trials)
                for key, d, r in zip(group, trials, stats, strict=True):
                    with self.subTest(name=key):
                        self.assertTrue(d["complete"])
                        self.assertEqual(d["slots"], slots)
                        self.assertEqual(d["mode"], mode)
                        self.assertEqual(d["length"], 512)
                        self.assertEqual(int(key[-1]), r["threshold"])
                        self.assertEqual(d["rounds"], 2)
                        self.assertEqual(d["files"], trials[0]["files"])
                        self.assertEqual(d["files"]["ggml-vulkan.dll"], gpu)
                        self.assertEqual({k for k in old if d["files"][k] != old[k]},
                                         {"llama-server-impl.dll", "ggml-vulkan.dll"})
                        self.assertEqual(tuple(r[k] for k in ("total_s", "median_ms", "rows", "same",
                                                             "accepted", "proposed", "tails", "clipped")),
                                         EXPECTED[key])
                        if mode == "mixed":
                            self.assertEqual(sum(b["group"] == "forced" for b in d["cases"]), 8)
                            self.assertEqual(sum(b["group"] == "normal" for b in d["cases"]), 8)
                        checked.add(key)
        self.assertEqual(checked, EXPECTED.keys())

    def test_reject_clipping_before_budget(self):
        bad = get("tail2-short-3")
        bad["tails"][0][3] += 1
        with self.assertRaises(ValueError):
            PLAIN["verify"](bad)

    def test_reject_changed_reply_count(self):
        bad = get("tail4-mixed-0")
        bad["cases"][2]["rows"][0]["n"] += 1
        with self.assertRaises(ValueError):
            PLAIN["verify"](bad)

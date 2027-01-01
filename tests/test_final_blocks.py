"""Check complete tail schedules, candidate counts, budgets and model outputs."""
import json
from pathlib import Path
import runpy
import unittest

ROOT = Path(__file__).resolve().parents[1] / "benchmarks" / "b390-parallel" / "turns"
PLAIN = runpy.run_path(str(ROOT / "tail_limits.py"))
GATED = runpy.run_path(str(ROOT / "gated_tail.py"))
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
    "u2-mixed-0": (23.342, 1474.34, 32, 32, 189, 306, 0, 0),
    "u2-mixed-2": (22.463, 1401.62, 32, 32, 193, 322, 10, 29),
    "u2-mixed-3": (22.137, 1355.69, 32, 32, 191, 296, 7, 17),
    "u4-mixed-0": (30.577, 1886.79, 64, 64, 187, 482, 0, 0),
    "u4-mixed-2": (29.792, 1827.42, 64, 60, 214, 512, 17, 43),
    "u4-mixed-3": (29.663, 1790.29, 64, 48, 213, 490, 18, 36),
    "u2-short-0": (25.237, 1217.4, 44, 44, 196, 396, 0, 0),
    "u2-short-2": (23.255, 1134.88, 44, 44, 224, 432, 27, 65),
    "u2-short-3": (22.988, 1102.17, 44, 44, 222, 430, 24, 54),
    "u4-short-0": (29.163, 1507.22, 88, 88, 348, 968, 0, 0),
    "u4-short-2": (27.51, 1371.06, 88, 86, 406, 1054, 59, 125),
    "u4-short-3": (27.957, 1406.5, 88, 86, 402, 1050, 53, 99),
    "u2-long-0": (22.96, 2848.82, 16, 16, 708, 988, 0, 0),
    "u2-long-2": (21.074, 2597.01, 16, 16, 736, 1018, 13, 43),
    "u2-long-3": (21.066, 2554.48, 16, 16, 734, 1016, 10, 28),
    "u4-long-0": (34.037, 4581.92, 32, 32, 1400, 2209, 0, 0),
    "u4-long-2": (32.239, 4157.21, 32, 32, 1426, 2240, 29, 101),
    "u4-long-3": (32.203, 4139.44, 32, 32, 1419, 2223, 19, 51),
}


def get(tag):
    return json.loads((ROOT/(tag+".json")).read_bytes())


class FinalBlocks(unittest.TestCase):
    def test_reports(self):
        checked = set()
        old = get("ref-bytes2")["files"]
        gpu = get("code2-on")["files"]["ggml-vulkan.dll"]
        for prefix, driver in (("tail", PLAIN), ("u", GATED)):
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
                            if prefix == "u":
                                owners = driver["check_tasks"](d)
                                for slot, task, *_, left in d["tails"]:
                                    owner, kind, n = owners[task]
                                    self.assertEqual(slot, owner)
                                    self.assertNotEqual(kind, "forced")
                                    self.assertGreaterEqual(n, 6)
                                    self.assertLess(left, n)
                            checked.add(key)
        self.assertEqual(checked, EXPECTED.keys())

    def test_reject_clipping_before_budget(self):
        bad = get("u2-short-3")
        bad["tails"][0][3] += 1
        with self.assertRaises(ValueError):
            GATED["verify"](bad)

    def test_reject_padding_on_positive_bias(self):
        bad = get("u4-mixed-3")
        for step, line in zip(bad["cases"], bad["tasks"], strict=True):
            if step["group"] == "forced":
                for i, r in enumerate(step["rows"]):
                    if r["n"] > 4:
                        bad["tails"].append([i, line[i], 6, 2, 3])
                        with self.assertRaises(ValueError):
                            GATED["verify"](bad)
                        return
        self.fail("No forced control")

    def test_array_indices_can_move_but_must_match_task_ids(self):
        data = get("u4-short-3")
        case, line = data["cases"][2], data["tasks"][2]
        rows = case["rows"]
        self.assertEqual([r["n"] for r in rows], [3]*4)
        original = GATED["verify"](data)
        rows[1]["slot"], rows[2]["slot"] = 2, 1
        with self.assertRaisesRegex(ValueError, "array index"):
            GATED["verify"](data)
        line[1], line[2] = line[2], line[1]
        self.assertEqual(GATED["verify"](data), original)
        rows[1]["slot"] = 1
        with self.assertRaisesRegex(ValueError, "duplicate slot"):
            GATED["verify"](data)

    def test_pinned_clients_cannot_be_remapped(self):
        data = get("u4-mixed-0")
        a, b = data["cases"][0]["rows"][:2]
        a["slot"], b["slot"] = b["slot"], a["slot"]
        with self.assertRaisesRegex(ValueError, "Pinned client"):
            GATED["verify"](data)

    def test_reject_padding_on_small_reply(self):
        bad = get("u2-short-3")
        for step, line in zip(bad["cases"], bad["tasks"], strict=True):
            if step["group"] == "short" and step["rows"][0]["n"] == 5:
                bad["tails"].append([0, line[0], 6, 2, 3])
                with self.assertRaises(ValueError):
                    GATED["verify"](bad)
                return
        self.fail("No five-token reply")

    def test_reject_changed_reply_count(self):
        bad = get("tail4-mixed-0")
        bad["cases"][2]["rows"][0]["n"] += 1
        with self.assertRaises(ValueError):
            PLAIN["verify"](bad)

    def test_short_budget_breakdown(self):
        for n, band, expected in (
            (2, "3–5", [[4.328,12,12,0,6],[4.233,12,12,3,6],[4.166,12,12,5,6]]),
            (2, "6", [[2.208,4,4,0,2],[2.379,4,4,0,2],[2.204,4,4,1,2]]),
            (2, "7", [[3.044,4,4,0,2],[2.521,4,4,2,2],[3.012,4,4,1,2]]),
            (2, "8–17", [[15.657,24,24,0,12],[14.122,24,24,11,12],[13.606,24,24,11,12]]),
            (4, "3–5", [[4.607,24,24,0,6],[4.553,24,24,5,6],[4.69,24,24,2,6]]),
            (4, "6", [[2.395,8,8,0,2],[3.264,8,8,0,2],[3.176,8,8,0,2]]),
            (4, "7", [[2.884,8,8,0,2],[3.246,6,8,0,2],[2.98,6,8,0,2]]),
            (4, "8–17", [[19.277,48,48,0,12],[16.447,48,48,10,12],[17.112,48,48,10,12]]),
        ):
            with self.subTest(slots=n, band=band):
                selected = {"3–5": (3, 4, 5), "6": (6,), "7": (7,), "8–17": (8, 9, 13, 15, 16, 17)}[band]
                samples = [get(f"u{n}-short-{k}")["cases"] for k in (0, 2, 3)]
                batches = [[b for b in blocks if b["turn"] >= 0 and b["rows"][0]["n"] in selected]
                           for blocks in samples]
                self.assertEqual(len(batches[0]), 2*len(selected))
                stats = []
                for trial in batches:
                    pairs = list(zip(batches[0], trial, strict=True))
                    positions = [(r, s) for a, b in pairs for r, s in zip(a["rows"], b["rows"], strict=True)]
                    stats.append([round(sum(c["ms"] for c in trial)/1000, 3),
                                  sum(x["output"] == y["output"] for x, y in positions),
                                  len(positions), sum(b["ms"] < a["ms"] for a, b in pairs), len(trial)])
                self.assertEqual(stats, expected)

"""Verify independent HTTP timings separately from one-call arrays."""
import json
from pathlib import Path
import unittest

from scripts import batch_probe as probe

ROOT = Path(__file__).resolve().parents[1] / "benchmarks" / "b390-parallel" / "turns"
# Median ms, total s, faster batches, saves, restores, direct, folds,
# first tokens equal, top 6 equal, count, waits, early wakes, max us, total wait ms.
EXPECTED = {
    "cq2-clients512-off": (593.614, 18.375, 0, 40, 40, 0, 0, 82, 82, 82, 0, 0, 0, 0),
    "cq2-clients512-on": (623.139, 18.896, 16, 19, 19, 21, 0, 82, 4, 82, 0, 0, 0, 0),
    "cq2-clients4096-off": (645.72, 18.822, 0, 40, 40, 0, 0, 82, 82, 82, 0, 0, 0, 0),
    "cq2-clients4096-on": (696.344, 21.574, 12, 25, 25, 17, 0, 82, 0, 82, 0, 0, 0, 0),
    "cq4-clients512-off": (790.143, 22.491, 0, 122, 122, 0, 0, 164, 164, 164, 0, 0, 0, 0),
    "cq4-clients512-on": (903.303, 25.564, 5, 98, 98, 26, 0, 158, 0, 164, 0, 0, 0, 0),
    "cq4-clients4096-off": (946.805, 27.304, 0, 120, 120, 0, 0, 164, 164, 164, 0, 0, 0, 0),
    "cq4-clients4096-on": (1062.764, 29.412, 8, 91, 91, 35, 0, 158, 2, 164, 0, 0, 0, 0),
    "w2-512-0": (609.714, 19.521, 0, 24, 24, 18, 0, 82, 82, 82, 0, 0, 0, 0),
    "w2-512-1500": (628.181, 19.698, 13, 24, 24, 18, 0, 82, 0, 82, 24, 0, 16928, 240.478),
    "w2-512-4000": (590.41, 18.749, 17, 19, 19, 22, 0, 82, 2, 82, 18, 0, 18964, 198.484),
    "w2-4096-0": (630.987, 19.968, 0, 21, 21, 21, 0, 82, 82, 82, 0, 0, 0, 0),
    "w2-4096-1500": (658.605, 21.414, 10, 17, 17, 24, 0, 82, 2, 82, 18, 2, 17007, 181.016),
    "w2-4096-4000": (623.601, 20.042, 16, 15, 15, 25, 0, 82, 2, 82, 16, 2, 18904, 172.418),
    "w4-512-0": (784.005, 24.427, 0, 71, 71, 56, 0, 164, 164, 164, 0, 0, 0, 0),
    "w4-512-1500": (780.868, 24.354, 15, 77, 77, 47, 0, 161, 0, 164, 34, 10, 16968, 265.368),
    "w4-512-4000": (797.808, 24.154, 17, 49, 49, 76, 0, 164, 4, 164, 39, 17, 18814, 259.292),
    "w4-4096-0": (1066.562, 29.675, 0, 83, 83, 42, 0, 164, 164, 164, 0, 0, 0, 0),
    "w4-4096-1500": (1005.899, 28.974, 18, 70, 70, 55, 0, 161, 2, 164, 36, 11, 18373, 284.232),
    "w4-4096-4000": (898.837, 26.797, 21, 46, 46, 78, 0, 159, 2, 164, 38, 24, 18655, 168.572),
    "wf2-512-0": (508.281, 15.241, 0, 18, 18, 22, 55, 82, 82, 82, 0, 0, 0, 0),
    "wf2-512-1500": (483.221, 14.879, 14, 20, 20, 21, 54, 82, 0, 82, 20, 1, 16273, 143.705),
    "wf2-512-4000": (485.072, 15.594, 15, 18, 18, 23, 56, 82, 0, 82, 21, 3, 18741, 196.471),
    "wf4-512-0": (760.783, 22.831, 0, 106, 106, 30, 87, 164, 164, 164, 0, 0, 0, 0),
    "wf4-512-1500": (763.565, 22.394, 11, 101, 99, 39, 93, 161, 0, 164, 30, 4, 16466, 234.644),
    "wf4-512-4000": (717.324, 21.944, 16, 91, 91, 41, 86, 161, 0, 164, 32, 11, 19535, 287.674),
    "wr2-4096-0": (644.673, 21.189, 0, 17, 17, 24, 0, 82, 82, 82, 0, 0, 0, 0),
    "wr2-4096-4000": (615.524, 19.68, 18, 12, 12, 28, 0, 82, 2, 82, 14, 3, 17574, 136.77),
    "wr4-4096-0": (946.766, 29.449, 0, 77, 77, 48, 0, 164, 164, 164, 0, 0, 0, 0),
    "wr4-4096-4000": (940.972, 28.353, 19, 52, 52, 73, 0, 162, 1, 164, 45, 24, 19103, 269.721),
}


def read(tag):
    return json.loads((ROOT/(tag+".json")).read_bytes())


class Clients(unittest.TestCase):
    def test_independent_launches(self):
        checked = set()
        for tag, expected in EXPECTED.items():
            with self.subTest(tag=tag):
                name, mode = tag.rsplit("-", 1)
                trial = read(tag)
                queue = name.startswith("cq")
                base = read(name + ("-off" if queue else "-0"))
                self.assertTrue(trial["separate"])
                self.assertEqual(trial["files"], base["files"])
                self.assertEqual((trial["rounds"], trial["checkpoints"], trial["pattern"]), (3, 6, "code"))
                self.assertGreaterEqual(trial["min_free_mib"], 256)
                self.assertFalse(trial["no_batch_gemm"] or trial["keep_idle"])
                self.assertEqual(trial["no_queue_reuse"], mode == "off")
                trace = trial["dispatch"]
                waits = trace.get("waits", [])
                if not queue:
                    self.assertEqual(trial["arrival_us"], int(mode))
                    self.assertEqual(trial["fold"], name.startswith("wf"))
                    self.assertFalse(trace["merged"] and not trial["fold"])
                    self.assertTrue(all(us >= 0 and ready in (0, 1) for us, ready in waits))
                    self.assertFalse(waits and mode == "0")
                _, r = probe.compare([base, trial])
                self.assertEqual(r["same_slot"], r["rows"])
                for batch in trial["cases"]:
                    self.assertEqual([row["slot"] for row in batch["rows"]], list(range(trial["slots"])))
                a, b = ([c["ms"] for c in d["cases"] if c["turn"] >= 0] for d in (base, trial))
                self.assertEqual(len(b), 30)
                faster = sum(x < y for x, y in zip(b, a, strict=True))
                actual = (r["all_ms"], round(sum(b)/1000, 3), faster, trace["saves"], trace["restores"],
                          trace["retained"], trace.get("merged", 0), r["same_first"], r["same_top6"], r["rows"],
                          len(waits), sum(x[1] for x in waits), max((x[0] for x in waits), default=0),
                          round(sum(x[0] for x in waits)/1000, 3))
                self.assertEqual(actual, expected)
                checked.add(tag)
        self.assertEqual(set(EXPECTED), checked)

    def test_reject_physical_swap(self):
        d = read("cq2-clients512-off")
        a, b = d["cases"][0]["rows"]
        a["slot"], b["slot"] = b["slot"], a["slot"]
        with self.assertRaisesRegex(ValueError, "Pinned slot"):
            probe.compare([d])

    def test_reject_client_type_change(self):
        d = read("cq4-clients512-on")
        d["separate"] = "true"
        with self.assertRaisesRegex(ValueError, "submission"):
            probe.compare([d])

    def test_fold_uses_same_requests_as_separate_calls(self):
        expected = {
            (2, 0): [19.521, 15.241, 24, 82, 2, 82],
            (2, 1500): [19.698, 14.879, 24, 82, 0, 82],
            (2, 4000): [18.749, 15.594, 21, 82, 0, 82],
            (4, 0): [24.427, 22.831, 23, 162, 0, 164],
            (4, 1500): [24.354, 22.394, 17, 162, 0, 164],
            (4, 4000): [24.154, 21.944, 20, 163, 4, 164],
        }
        for (n, us), row in expected.items():
            with self.subTest(slots=n, delay=us):
                runs = [read(f"w{prefix}{n}-512-{us}") for prefix in ("", "f")]
                self.assertEqual(runs[0]["files"], runs[1]["files"])
                _, scores = probe.compare(runs)
                a, b = ([case["ms"] for case in d["cases"] if case["turn"] >= 0] for d in runs)
                self.assertEqual([round(sum(a)/1000, 3), round(sum(b)/1000, 3),
                                  sum(y < x for x, y in zip(a, b, strict=True)), scores["same_first"],
                                  scores["same_top6"], scores["rows"]], row)

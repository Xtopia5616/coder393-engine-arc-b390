"""Check that a miss and a bypass use identical inputs, but stay separate in reports."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parents[1] / "benchmarks/b390-parallel/rc6"
tools = runpy.run_path(str(HERE / "compare_misses.py"))


class MissOrders(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = {k: tools["group"](v) for k, v in tools["GROUPS"].items()}

    def test_two_orders(self):
        seen = set()
        for key, name, skipped, cold, resume in (
            ("one-1k", "daily-single1", 0, 6, 6),
            ("one-1k", "single1", 0, 6, 6),
            ("one-1k", "dual1", 0, 6, 6),
            ("one-4k", "daily-single4", 0, 6, 6),
            ("one-4k", "single4", 0, 6, 6),
            ("one-4k", "dual4", 8192, 6, 6),
            ("one-8k", "daily-single8", 0, 6, 6),
            ("one-8k", "single8", 0, 6, 6),
            ("one-8k", "dual8", 40960, 6, 6),
            ("one-16k", "daily-single16", 0, 6, 6),
            ("one-16k", "single16", 0, 6, 6),
            ("one-16k", "dual16", 106496, 6, 6),
            ("one-32k", "daily-single32", 0, 6, 6),
            ("one-32k", "single32", 0, 6, 6),
            ("one-32k", "one32", 237568, 6, 6),
            ("one-60k", "daily-single60", 0, 6, 4),
            ("one-60k", "single60", 0, 6, 4),
            ("one-60k", "dual60", 466944, 6, 6),
            ("two-8k", "base4-two8", 0, 12, 12),
            ("two-8k", "base5-two8", 77312, 12, 12),
            ("two-8k", "two8", 77312, 12, 12),
            ("four-4k", "base4-four4", 0, 23, 19),
            ("four-4k", "base5-four4", 16384, 24, 21),
            ("four-4k", "four4", 16384, 24, 20),
        ):
            with self.subTest(series=key, column=name):
                d = self.data[key]["control"][name]
                self.assertEqual((d["skipped"], d["cold"], d["resume"]), (skipped, cold, resume))
                seen.add(name)
        self.assertEqual(seen, {n for names in tools["GROUPS"].values() for n in names})

    def test_times_and_throughput(self):
        for key, name, times, cold, warm, repeated in (
            ("one-1k", "daily-miss-single1", (1510.229, 1775.486, 3291.323), 678.04, 36.05, [5,5]),
            ("one-1k", "miss-single1", (1533.729, 1777.368, 3323.091), 667.65, 36.01, [5,5]),
            ("one-1k", "miss-dual1", (1522.954, 1659.986, 3182.94), 672.38, 38.55, [1,1]),
            ("one-4k", "daily-miss-single4", (5540.813, 1636.33, 7174.436), 739.24, 39.11, [1,1]),
            ("one-4k", "miss-single4", (5574.927, 1647.188, 7206.683), 734.72, 38.85, [1,1]),
            ("one-4k", "miss-dual4", (5675.104, 1645.414, 7325.478), 721.75, 38.9, [1,1]),
            ("one-8k", "daily-miss-single8", (11147.136, 1689.404, 12968.182), 734.9, 37.88, [1,1]),
            ("one-8k", "miss-single8", (11167.987, 1674.569, 12883.048), 733.53, 38.22, [1,1]),
            ("one-8k", "miss-dual8", (11366.462, 1650.562, 13066.456), 720.72, 38.77, [1,1]),
            ("one-16k", "daily-miss-single16", (22337.679, 1702.534, 24069.383), 733.47, 37.59, [1,1]),
            ("one-16k", "miss-single16", (22305.702, 1701.928, 24036.462), 734.52, 37.6, [1,1]),
            ("one-16k", "miss-dual16", (23016.259, 1846.591, 24927.239), 711.84, 34.66, [1,1]),
            ("one-32k", "daily-miss-single32", (46713.367, 1741.767, 48488.605), 701.47, 36.74, [1,1]),
            ("one-32k", "miss-single32", (47191.151, 1742.635, 49061.08), 694.37, 36.73, [1,1]),
            ("one-32k", "miss-one32", (48534.485, 1915.555, 50465.269), 675.15, 33.41, [1,1]),
            ("one-60k", "daily-miss-single60", (93390.117, 1921.244, 95342.878), 657.89, 33.31, [1,1]),
            ("one-60k", "miss-single60", (93856.457, 1957.341, 95825.155), 654.62, 32.7, [1,1]),
            ("one-60k", "miss-dual60", (97012.788, 1914.845, 98918.789), 633.32, 33.42, [1,1]),
            ("two-8k", "base4-miss-two8", (28061.107, 3584.069, 31980.005), 584.26, 35.71, [1,4]),
            ("two-8k", "base5-miss-two8", (22981.995, 3464.208, 26575.751), 713.38, 36.95, [1,4]),
            ("two-8k", "miss-two8", (22960.637, 3112.913, 26056.133), 714.05, 41.12, [1,4]),
            ("four-4k", "base4-miss-four4", (30592.188, 5809.137, 36297.094), 537.72, 44.07, [4,4]),
            ("four-4k", "base5-miss-four4", (24050.122, 5239.309, 29289.431), 683.99, 48.86, [1,4]),
            ("four-4k", "miss-four4", (24223.202, 5218.315, 29427.087), 679.1, 49.06, [1,4]),
        ):
            with self.subTest(series=key, column=name):
                d = self.data[key]["runs"][name]
                self.assertEqual(d["replay_prompt"], repeated)
                self.assertEqual(tuple(d["median_ms"][k] for k in ("cold", "resume", "total")), times)
                self.assertEqual((d["cold_tps"], d["resume_tps"]), (cold, warm))

    def test_comparisons(self):
        for key, name, times, outputs in (
            ("one-1k", "daily-miss-single1", (0.84, -6.51, -3.29), (6, 0, 6, 6)),
            ("one-1k", "miss-single1", (-0.7, -6.6, -4.22), (6, 0, 6, 6)),
            ("one-4k", "daily-miss-single4", (2.42, 0.56, 2.11), (6, 0, 6, 6)),
            ("one-4k", "miss-single4", (1.8, -0.11, 1.65), (6, 0, 6, 6)),
            ("one-8k", "daily-miss-single8", (1.97, -2.3, 0.76), (6, 0, 6, 6)),
            ("one-8k", "miss-single8", (1.78, -1.43, 1.42), (6, 0, 6, 6)),
            ("one-16k", "daily-miss-single16", (3.04, 8.46, 3.56), (6, 0, 6, 6)),
            ("one-16k", "miss-single16", (3.19, 8.5, 3.71), (6, 0, 6, 6)),
            ("one-32k", "daily-miss-single32", (3.9, 9.98, 4.08), (6, 0, 6, 6)),
            ("one-32k", "miss-single32", (2.85, 9.92, 2.86), (6, 0, 6, 6)),
            ("one-60k", "daily-miss-single60", (3.88, -0.33, 3.75), (6, 0, 6, 6)),
            ("one-60k", "miss-single60", (3.36, -2.17, 3.23), (6, 0, 6, 6)),
            ("two-8k", "base4-miss-two8", (-18.18, -13.15, -18.52), (12, 0, 12, 12)),
            ("two-8k", "base5-miss-two8", (-0.09, -10.14, -1.96), (12, 4, 12, 12)),
            ("four-4k", "base4-miss-four4", (-20.82, -10.17, -18.93), (21, 0, 18, 24)),
            ("four-4k", "base5-miss-four4", (0.72, -0.4, 0.47), (24, 15, 22, 24)),
        ):
            with self.subTest(series=key, column=name):
                d = self.data[key]["relative_to"][name]
                self.assertEqual(tuple(d["wall_change_pct"][k] for k in ("cold", "resume", "total")), times)
                self.assertEqual(tuple(d[k] for k in ("same_first", "same_top6", "same_generation", "generated")),
                                 outputs)

    def test_do_not_mix_modes_or_misidentify_a_miss(self):
        load = tools["base"]["load_series"]
        forced, miss = load("dual8")[0], load("miss-dual8")[0]
        match = tools["matched"]
        with self.assertRaisesRegex(ValueError, "bypass"):
            match(miss, forced)
        with self.assertRaisesRegex(ValueError, "Deferred draft"):
            match(forced, dict(miss, dispatch=dict(miss["dispatch"], deferred_tokens=1)))
        with self.assertRaisesRegex(ValueError, "settings"):
            match(forced, dict(miss, no_batch_gemm=True))
        with self.assertRaisesRegex(ValueError, "configuration"):
            match(forced, dict(miss, files={}))
        changed = deepcopy(miss)
        for phase in changed["cases"][:2]:
            phase["rows"][0]["input"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "first-token replacement"):
            match(forced, changed)

    def test_one_active_pairwise_variation(self):
        fields = ("low", "high", "faster", "faster_twice", "slower_twice")
        for name, baseline, expected in (
            ("one-1k", "miss-single1", ((-2.39, 4.54, 4, 1, 0), (-10.3, -1.85, 6, 3, 0), (-6.65, 1.12, 5, 2, 0))),
            ("one-4k", "miss-single4", ((0.22, 3.17, 0, 0, 3), (-5.86, 2.43, 3, 1, 1), (-0.19, 2.32, 1, 0, 2))),
            ("one-8k", "miss-single8", ((0.21, 3.14, 0, 0, 3), (-2.19, 16.12, 4, 2, 1), (0.08, 4.45, 0, 0, 3))),
            ("one-16k", "miss-single16", ((2.59, 4.63, 0, 0, 3), (-1.95, 24.68, 2, 0, 1), (2.58, 5.95, 0, 0, 3))),
            ("one-32k", "miss-single32", ((1.93, 3.53, 0, 0, 3), (-0.55, 22.36, 1, 0, 2), (1.84, 3.94, 0, 0, 3))),
            ("one-60k", "miss-single60", ((2.66, 3.9, 0, 0, 3), (-3.9, 13.93, 4, 2, 1), (2.54, 3.96, 0, 0, 3))),
        ):
            with self.subTest(name=name):
                observed = self.data[name]["relative_to"][baseline]["paired"]
                self.assertEqual(tuple(tuple(observed[k][v] for v in fields)
                                       for k in ("cold", "resume", "total")), expected)

    def test_32k_same_output_different_draft_progress(self):
        load = tools["base"]["load_series"]
        trials = zip(load("miss-single32"), load("miss-one32"), strict=True)
        for (a, b), elapsed in zip(trials, ((1707, 2088), (1728, 2059)), strict=True):
            cases = [next(c for c in run["cases"] if c["turn"] == 0 and c["group"] == "resume") for run in (a, b)]
            self.assertEqual(tuple(round(c["ms"]) for c in cases), elapsed)
            x, y = (c["rows"][0] for c in cases)
            for k in ("input", "output", "cached", "prompt", "n"):
                self.assertEqual(x[k], y[k])
            self.assertEqual((x["prompt"], x["n"]), (1, 64))
            self.assertEqual([(r["accepted"], r["proposed"]) for r in (x, y)], [(55, 66), (54, 68)])
            self.assertGreater(y["decode"] - x["decode"], 300)
            self.assertLess(abs(y["pp"] - x["pp"]), 20)

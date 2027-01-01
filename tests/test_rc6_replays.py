"""Replay prompts in both launch orders, reject missing or shifted data."""
from pathlib import Path
import runpy
import unittest

ROOT = Path(__file__).resolve().parents[1] / "benchmarks" / "b390-parallel"
report = runpy.run_path(str(ROOT / "rc6" / "compare_runs.py"))
read = report["load_series"]


def build_record():
    return {k: report["group"](columns) for k, columns in report["GROUPS"].items()}


class ResidentOrders(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = build_record()

    def test_both_orders(self):
        checked = []
        for series, rows in (
            ("one-1k", (
                ("daily-single1", 1, (1434.78, 3222.611, 4649.831), 713.7, 19.86, 330, 396, [1024,1024]),
                ("single1", 1, (1402.322, 3066.133, 4485.623), 730.22, 20.87, 330, 396, [1024,1024]),
                ("dual1", 2, (1656.621, 1843.413, 3504.73), 618.13, 34.72, 330, 384, [1,1]),
            )),
            ("one-4k", (
                ("daily-single4", 1, (5329.509, 1581.976, 6909.731), 768.55, 40.46, 330, 396, [1,1]),
                ("single4", 1, (5325.975, 1579.254, 6898.041), 769.06, 40.53, 330, 396, [1,1]),
                ("dual4", 2, (5556.488, 1595.802, 7148.119), 737.16, 40.11, 330, 384, [1,1]),
            )),
            ("one-8k", (
                ("daily-single8", 1, (10763.027, 1591.735, 12354.16), 761.12, 40.21, 330, 396, [1,1]),
                ("single8", 1, (10779.773, 1618.871, 12402.442), 759.94, 39.53, 330, 396, [1,1]),
                ("dual8", 2, (11107.195, 1594.034, 12718.93), 737.54, 40.15, 330, 384, [1,1]),
            )),
            ("one-16k", (
                ("daily-single16", 1, (22038.452, 1670.022, 23723.789), 743.43, 38.32, 328, 408, [1,1]),
                ("single16", 1, (22004.152, 1647.333, 23687.386), 744.59, 38.85, 328, 408, [1,1]),
                ("dual16", 2, (22586.507, 1643.94, 24242.594), 725.39, 38.93, 328, 392, [1,1]),
            )),
            ("one-32k", (
                ("daily-single32", 1, (45368.251, 1784.137, 47186.5), 722.27, 35.87, 326, 420, [1,1]),
                ("single32", 1, (45562.514, 1793.553, 47342.515), 719.19, 35.68, 326, 420, [1,1]),
                ("one32", 2, (45858.156, 1825.523, 47683.678), 714.55, 35.06, 328, 392, [1,1]),
            )),
            ("one-60k", (
                ("daily-single60", 1, (98953.726, 2104.032, 101057.758), 620.9, 30.42, 326, 420, [1,1]),
                ("single60", 1, (97811.781, 2079.992, 99727.984), 628.15, 30.77, 326, 420, [1,1]),
                ("dual60", 2, (98126.101, 2045.653, 100117.913), 626.13, 31.29, 326, 408, [1,1]),
            )),
            ("two-1k", (
                ("base4-two1", 2, (3599.537, 3646.814, 7275.055), 572.02, 35.1, 628, 850, [1,1]),
                ("base5-two1", 2, (3432.265, 3905.389, 7414.197), 599.9, 32.78, 622, 828, [1,1]),
                ("two1", 2, (3213.626, 3125.374, 6378.403), 640.71, 40.96, 626, 866, [1,1]),
            )),
            ("two-4k", (
                ("base4-two4", 2, (12878.01, 3247.977, 16135.306), 636.98, 39.41, 618, 834, [1,4]),
                ("base5-two4", 2, (11359.757, 3328.395, 14688.152), 722.11, 38.46, 619, 834, [1,4]),
                ("two4", 2, (11383.239, 2757.331, 14118.041), 720.62, 46.42, 636, 851, [1,4]),
            )),
            ("two-8k", (
                ("base4-two8", 2, (27064.544, 3392.586, 30545.614), 605.77, 37.73, 617, 836, [1,4]),
                ("base5-two8", 2, (22211.482, 3336.467, 25597.457), 738.13, 38.36, 612, 838, [1,4]),
                ("two8", 2, (22189.965, 2901.095, 25079.203), 738.85, 44.12, 634, 860, [1,4]),
            )),
            ("two-16k", (
                ("base4-two16", 2, (59373.174, 3450.287, 62838.612), 552.08, 37.1, 612, 838, [1,4]),
                ("base5-two16", 2, (44795.088, 3502.815, 48364.947), 731.75, 36.54, 610, 850, [1,4]),
                ("two16", 2, (44477.478, 2971.048, 47461.203), 736.98, 43.08, 634, 864, [1,4]),
            )),
            ("four-1k", (
                ("base4-four1", 4, (7826.823, 6283.107, 13945.391), 531.76, 40.74, 1198, 1777, [1,1]),
                ("base5-four1", 4, (7244.531, 6197.175, 13487.018), 574.5, 41.31, 1200, 1822, [1,1]),
                ("four1", 4, (7052.36, 5298.544, 12504.34), 590.16, 48.32, 1222, 1881, [1,1]),
            )),
            ("four-4k", (
                ("base4-four4", 4, (29533.69, 5400.665, 34934.772), 556.99, 47.4, 1211, 1894, [4,4]),
                ("base5-four4", 4, (23264.649, 5101.991, 28377.63), 707.08, 50.18, 1228, 1801, [4,4]),
                ("four4", 4, (23398.703, 4971.002, 28335.774), 703.03, 51.5, 1244, 1800, [1,4]),
            )),
            ("four-8k", (
                ("base4-four8", 4, (65843.625, 5366.256, 71345.84), 498.67, 47.71, 1208, 1848, [1,4]),
                ("base5-four8", 4, (45618.452, 5695.493, 51311.096), 719.75, 44.95, 1201, 1898, [1,4]),
                ("four8", 4, (45953.947, 5634.155, 51606.236), 714.5, 45.44, 1217, 1915, [1,4]),
            )),
        ):
            for col, slots, ms, cold, warm, accepted, proposed, repeated in rows:
                with self.subTest(series=series, col=col):
                    d = self.data[series]["runs"][col]
                    self.assertEqual(d["replay_prompt"], repeated)
                    self.assertEqual(d["slots"], slots)
                    self.assertGreaterEqual(d["free_mib"], 256)
                    self.assertTrue(all(p > 0 for p in d["peak_shared_gib"]))
                    self.assertEqual(tuple(d["median_ms"][k] for k in ("cold", "resume", "total")), ms)
                    self.assertEqual((d["cold_tps"], d["resume_tps"]), (cold, warm))
                    self.assertEqual((d["accepted"], d["proposed"]), (accepted, proposed))
                    self.assertEqual(len(d["order_ms"]), 2)
                    checked.append(col)
        self.assertEqual(len(set(checked)), 39)
        self.assertEqual(set(self.data), set(report["GROUPS"]))

    def test_speed_and_output_match(self):
        for series, column, change, matches in (
            ("one-1k", "daily-single1", (15.46, -42.8, -24.63), (6, 0, 6, 6)),
            ("one-1k", "single1", (18.13, -39.88, -21.87), (6, 0, 6, 6)),
            ("one-4k", "daily-single4", (4.26, 0.87, 3.45), (6, 0, 6, 6)),
            ("one-4k", "single4", (4.33, 1.05, 3.63), (6, 0, 6, 6)),
            ("one-8k", "daily-single8", (3.2, 0.14, 2.95), (6, 0, 6, 6)),
            ("one-8k", "single8", (3.04, -1.53, 2.55), (6, 0, 6, 6)),
            ("one-16k", "daily-single16", (2.49, -1.56, 2.19), (6, 0, 6, 6)),
            ("one-16k", "single16", (2.65, -0.21, 2.34), (6, 0, 6, 6)),
            ("one-32k", "daily-single32", (1.08, 2.32, 1.05), (6, 0, 6, 6)),
            ("one-32k", "single32", (0.65, 1.78, 0.72), (6, 0, 6, 6)),
            ("one-60k", "daily-single60", (-0.84, -2.77, -0.93), (6, 0, 4, 6)),
            ("one-60k", "single60", (0.32, -1.65, 0.39), (6, 0, 4, 6)),
            ("two-1k", "base4-two1", (-10.72, -14.3, -12.33), (12, 0, 8, 12)),
            ("two-1k", "base5-two1", (-6.37, -19.97, -13.97), (12, 12, 12, 12)),
            ("two-4k", "base4-two4", (-11.61, -15.11, -12.5), (12, 0, 12, 12)),
            ("two-4k", "base5-two4", (0.21, -17.16, -3.88), (12, 12, 12, 12)),
            ("two-8k", "base4-two8", (-18.01, -14.49, -17.9), (12, 0, 12, 12)),
            ("two-8k", "base5-two8", (-0.1, -13.05, -2.02), (12, 12, 12, 12)),
            ("two-16k", "base4-two16", (-25.09, -13.89, -24.47), (12, 0, 12, 12)),
            ("two-16k", "base5-two16", (-0.71, -15.18, -1.87), (12, 12, 12, 12)),
            ("four-1k", "base4-four1", (-9.89, -15.67, -10.33), (22, 0, 19, 24)),
            ("four-1k", "base5-four1", (-2.65, -14.5, -7.29), (24, 24, 21, 24)),
            ("four-4k", "base4-four4", (-20.77, -7.96, -18.89), (22, 0, 16, 24)),
            ("four-4k", "base5-four4", (0.58, -2.57, -0.15), (24, 24, 19, 24)),
            ("four-8k", "base4-four8", (-30.21, 4.99, -27.67), (24, 0, 20, 24)),
            ("four-8k", "base5-four8", (0.74, -1.08, 0.58), (24, 24, 21, 24)),
        ):
            with self.subTest(series=series, column=column):
                score = self.data[series]["relative_to"][column]
                self.assertEqual(tuple(score["wall_change_pct"][k] for k in ("cold", "resume", "total")), change)
                self.assertEqual(tuple(score[k] for k in ("same_first", "same_top6", "same_generation", "generated")),
                                 matches)

    def test_mismatched_or_incomplete(self):
        for field in ("files", "length", "cases", "input"):
            a, b = read("single8"), read("dual8")
            with self.subTest(field=field):
                if field == "files":
                    b[1]["files"]["llama.dll"] = "0"*64
                elif field == "length":
                    b[1]["length"] += 512
                elif field == "cases":
                    b[0]["cases"].pop()
                else:
                    for c in b[0]["cases"][-2:]:
                        c["rows"][0]["input"] = "e"*64
                with self.assertRaises(ValueError):
                    report["compare"](a, b)

    def test_do_not_pool_unrelated_orders(self):
        with self.assertRaises(ValueError):
            report["summarize"](read("dual8")[:1])
        with self.assertRaises(ValueError):
            report["compare"](read("dual8"), read("two8"))

    def test_one_active_pairwise_variation(self):
        fields = ("low", "high", "faster", "faster_twice", "slower_twice")
        for name, baseline, expected in (
            ("one-1k", "single1", ((11.28, 24.17, 0, 0, 3), (-46.04, -37.13, 6, 3, 0), (-27.62, -17.58, 6, 3, 0))),
            ("one-4k", "single4", ((3.44, 4.93, 0, 0, 3), (0.59, 3.07, 0, 0, 3), (2.84, 3.93, 0, 0, 3))),
            ("one-8k", "single8", ((1.8, 3.85, 0, 0, 3), (-4.04, 3.6, 5, 2, 0), (1.56, 2.96, 0, 0, 3))),
            ("one-16k", "single16", ((1.32, 3.89, 0, 0, 3), (-10.02, 26.88, 3, 1, 1), (0.6, 5.36, 0, 0, 3))),
            ("one-32k", "single32", ((0.57, 1.17, 0, 0, 3), (-10.67, 12.51, 2, 1, 2), (0.43, 1.48, 0, 0, 3))),
            ("one-60k", "single60", ((-3.14, 3.27, 2, 0, 1), (-10.19, 11.2, 2, 1, 2), (-3.29, 3.09, 2, 0, 1))),
        ):
            with self.subTest(name=name):
                observed = self.data[name]["relative_to"][baseline]["paired"]
                self.assertEqual(tuple(tuple(observed[k][v] for v in fields)
                                       for k in ("cold", "resume", "total")), expected)

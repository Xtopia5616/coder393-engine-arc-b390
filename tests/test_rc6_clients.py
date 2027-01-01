"""Recompute whole-client latency, strict answers and the SWA boundaries."""
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parents[1] / "benchmarks/b390-parallel/rc6"
probe = runpy.run_path(str(HERE/"compare_clients.py"))
FIXED = {
    ("fixed", 2, 512, "base4-"): (474.878, 658.712, [15.012,13.904], 28.916, 0, 0, 164, 164, 164, 81, 81, 0, 0, 0, 0, 0, 0, 0, 0),
    ("fixed", 2, 512, "compare-"): (458.626, 642.818, [13.715,14.335], 28.05, 37, 3.78, 164, 0, 164, 80, 80, 0, 0, 0, 0, 0, 0, 0, 0),
    ("fixed", 2, 512, ""): (274.801, 374.905, [8.661,8.532], 17.193, 60, 40.43, 164, 1, 164, 11, 11, 69, 144, 27, 16, 426.87, 24.32, 11, 11),
    ("fixed", 2, 4096, "base4-"): (537.637, 589.142, [14.965,16.423], 31.388, 0, 0, 164, 164, 164, 80, 80, 0, 0, 0, 0, 0, 0, 0, 0),
    ("fixed", 2, 4096, "compare-"): (516.188, 545.606, [14.518,14.774], 29.292, 49, 3.35, 164, 0, 164, 80, 80, 0, 0, 0, 0, 0, 0, 0, 0),
    ("fixed", 2, 4096, ""): (485.747, 525.975, [13.789,13.893], 27.682, 58, 9.48, 164, 0, 164, 4, 4, 76, 0, 34, 30, 443.12, 23.106, 4, 4),
    ("fresh", 2, 512, "base4-"): (459.461, 655.172, [14.04,13.664], 27.704, 0, 0, 164, 164, 164, 81, 81, 0, 0, 0, 0, 0, 0, 0, 0),
    ("fresh", 2, 512, "compare-"): (465.404, 658.024, [14.457,14.547], 29.004, 26, -0.8, 164, 3, 164, 80, 80, 0, 0, 0, 0, 0, 0, 0, 0),
    ("fresh", 2, 512, ""): (280.368, 392.619, [8.707,8.628], 17.335, 58, 36.16, 164, 0, 164, 4, 4, 76, 144, 19, 15, 236.851, 24.271, 4, 4),
    ("fresh", 2, 4096, "base4-"): (528.76, 588.058, [15.312,15.366], 30.678, 0, 0, 164, 164, 164, 80, 80, 0, 0, 0, 0, 0, 0, 0, 0),
    ("fresh", 2, 4096, "compare-"): (518.351, 558.757, [14.604,14.958], 29.562, 46, 3.56, 164, 0, 164, 80, 80, 0, 0, 0, 0, 0, 0, 0, 0),
    ("fresh", 2, 4096, ""): (481.484, 541.204, [13.84,13.9], 27.74, 53, 10.4, 164, 0, 164, 13, 13, 67, 0, 30, 19, 465.039, 23.546, 13, 13),
    ("keep", 2, 512, "base4-"): (454.154, 514.065, [12.793,13.303], 26.096, 0, 0, 164, 164, 164, 80, 80, 0, 0, 0, 0, 0, 0, 0, 0),
    ("keep", 2, 512, "compare-"): (444.354, 482.763, [12.573,12.926], 25.499, 44, 1.89, 164, 0, 164, 80, 80, 0, 0, 0, 0, 0, 0, 0, 0),
    ("keep", 2, 512, ""): (273.159, 383.669, [8.299,8.465], 16.765, 59, 38.2, 164, 0, 164, 1, 1, 79, 144, 10, 9, 21.533, 20.766, 1, 1),
    ("keep", 2, 4096, "base4-"): (516.12, 568.93, [15.042,14.955], 29.997, 0, 0, 164, 164, 164, 80, 80, 0, 0, 0, 0, 0, 0, 0, 0),
    ("keep", 2, 4096, "compare-"): (511.438, 535.148, [14.54,14.526], 29.065, 50, 2.39, 164, 0, 164, 80, 80, 0, 0, 0, 0, 0, 0, 0, 0),
    ("keep", 2, 4096, ""): (474.733, 506.94, [13.44,13.537], 26.977, 60, 9.98, 164, 0, 164, 1, 1, 79, 0, 9, 9, 1.472, 0.462, 1, 1),
    ("fixed", 4, 512, "base4-"): (529.883, 617.729, [14.784,14.832], 29.616, 0, 0, 328, 328, 328, 240, 240, 0, 0, 0, 0, 0, 0, 0, 0),
    ("fixed", 4, 512, "compare-"): (523.638, 585.624, [14.377,14.547], 28.924, 43, 2.3, 324, 2, 328, 240, 240, 0, 0, 0, 0, 0, 0, 0, 0),
    ("fixed", 4, 512, ""): (333.837, 442.375, [10.447,10.161], 20.608, 59, 32.64, 322, 1, 328, 36, 36, 206, 198, 60, 41, 873.795, 26.028, 18, 27),
    ("fixed", 4, 4096, "base4-"): (703.94, 796.417, [19.416,19.754], 39.17, 0, 0, 328, 328, 328, 240, 240, 0, 0, 0, 0, 0, 0, 0, 0),
    ("fixed", 4, 4096, "compare-"): (688.667, 752.211, [19.06,18.915], 37.975, 52, 2.62, 319, 0, 328, 240, 240, 0, 0, 0, 0, 0, 0, 0, 0),
    ("fixed", 4, 4096, ""): (611.035, 715.673, [16.793,16.554], 33.346, 57, 16.95, 320, 0, 328, 17, 17, 224, 0, 72, 63, 776.319, 32.451, 9, 13),
    ("fresh", 4, 512, "base4-"): (527.787, 607.572, [14.765,14.585], 29.35, 0, 0, 328, 328, 328, 240, 240, 0, 0, 0, 0, 0, 0, 0, 0),
    ("fresh", 4, 512, "compare-"): (524.206, 583.321, [14.545,14.651], 29.195, 34, 1.04, 319, 0, 328, 240, 240, 0, 0, 0, 0, 0, 0, 0, 0),
    ("fresh", 4, 512, ""): (332.165, 435.556, [10.16,10.399], 20.56, 58, 32.77, 321, 0, 328, 29, 29, 212, 199, 54, 41, 816.275, 25.227, 12, 24),
    ("fresh", 4, 4096, "base4-"): (712.283, 800.998, [19.77,19.974], 39.743, 0, 0, 328, 328, 328, 240, 240, 0, 0, 0, 0, 0, 0, 0, 0),
    ("fresh", 4, 4096, "compare-"): (691.248, 757.368, [19.01,19.003], 38.013, 56, 3.92, 316, 0, 328, 240, 240, 0, 0, 0, 0, 0, 0, 0, 0),
    ("fresh", 4, 4096, ""): (615.249, 716.273, [16.744,16.94], 33.684, 57, 16.54, 317, 0, 328, 17, 17, 223, 0, 71, 64, 741.095, 23.493, 9, 17),
    ("keep", 4, 512, "base4-"): (528.495, 624.469, [14.631,14.938], 29.568, 0, 0, 328, 328, 328, 240, 240, 0, 0, 0, 0, 0, 0, 0, 0),
    ("keep", 4, 512, "compare-"): (527.995, 599.875, [14.444,14.647], 29.091, 40, 1.63, 321, 2, 328, 240, 240, 0, 0, 0, 0, 0, 0, 0, 0),
    ("keep", 4, 512, ""): (321.067, 431.731, [9.756,9.873], 19.629, 60, 37.66, 320, 4, 328, 4, 4, 237, 199, 9, 8, 29.75, 29.005, 0, 0),
    ("keep", 4, 4096, "base4-"): (698.608, 793.748, [19.047,19.609], 38.656, 0, 0, 328, 328, 328, 240, 240, 0, 0, 0, 0, 0, 0, 0, 0),
    ("keep", 4, 4096, "compare-"): (682.865, 767.194, [19.097,18.615], 37.711, 41, 2.38, 317, 0, 328, 240, 240, 0, 0, 0, 0, 0, 0, 0, 0),
    ("keep", 4, 4096, ""): (596.206, 665.172, [16.098,15.969], 32.066, 60, 16.65, 318, 0, 328, 2, 2, 238, 0, 55, 55, 18.999, 1.812, 1, 2),
}
ANSWERS = {
    (2, "base4-", "python"): ([8.988,8.754], 17.742, 674.886, 48, 48, 48, 0, 0, 192, 0, 48),
    (2, "base4-", "chat"): ([25.3,21.039], 46.339, 3842.889, 24, 24, 24, 0, 0, 1370, 0, 24),
    (2, "", "python"): ([6.014,6.02], 12.034, 499.231, 48, 48, 48, 0, 0, 192, 48, 48),
    (2, "", "chat"): ([19.471,21.36], 40.831, 3295.778, 24, 24, 24, 0, 0, 1315, 22, 24),
    (4, "base4-", "python"): ([10.744,10.98], 21.724, 906.358, 96, 96, 96, 0, 0, 384, 0, 96),
    (4, "base4-", "chat"): ([31.896,30.311], 62.207, 5199.494, 48, 48, 48, 0, 0, 2692, 0, 48),
    (4, "", "python"): ([8.474,8.65], 17.124, 709.398, 96, 96, 96, 0, 0, 384, 96, 96),
    (4, "", "chat"): ([26.643,28.73], 55.373, 4524.119, 48, 48, 48, 0, 0, 2733, 48, 48),
}
EDGES = {
    2: {"rows": 25, "cached": 25, "output": 24, "ranked": 23, "top": 8, "long": 2, "long_equal": 2, "folded": 9, "changed": [["edge", 0, 1]]},
    4: {"rows": 49, "cached": 49, "output": 48, "ranked": 45, "top": 16, "long": 4, "long_equal": 4, "folded": 19, "changed": [["long", 2, 1]]},
}


class IndependentClients(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = probe["report"]()

    def test_fixed_timings_and_slots(self):
        self.assertEqual(len(FIXED), 36)
        for (mode, n, length, key), expected in FIXED.items():
            with self.subTest(mode=mode, slots=n, length=length, version=key):
                v = self.results[n][mode][length][key]
                fields = ("ms", "p95", "runs", "seconds", "faster", "delta", "first", "top", "rows", "saves",
                          "restores", "queued", "folds", "waits", "wakes", "delay_ms", "max_ms",
                          "rechecks", "pending")
                self.assertEqual(tuple(v[k] for k in fields), expected)
                self.assertLessEqual(v["ms"], v["p95"])
                self.assertEqual(v["rows"], 82*n)
                self.assertLessEqual(v["wakes"], v["waits"])
                if key:
                    self.assertEqual(v["waits"], 0)
                    self.assertEqual(v["rechecks"], 0)
                self.assertLessEqual(v["rechecks"], v["pending"])
                if length >= 4096 or key:
                    self.assertEqual(v["folds"], 0)

    def test_socket_lifetime(self):
        for n, payload in self.results.items():
            for length, stats in payload["transport"].items():
                for version, v in stats.items():
                    a = payload["fresh"][length][version]
                    b = payload["keep"][length][version]
                    self.assertEqual((a["seconds"], b["seconds"]), (v["fresh"], v["reuse"]))
                    self.assertEqual(v["rows"], 82*n)
                    self.assertLessEqual(v["same"], v["rows"])
                    self.assertLessEqual(v["faster"], 60)
                    self.assertAlmostEqual(100*(1-b["seconds"]/a["seconds"]), v["delta"], delta=0.02)

    def test_strict_answers(self):
        self.assertEqual(len(ANSWERS), 8)
        for (n, key, kind), expected in ANSWERS.items():
            with self.subTest(slots=n, version=key, kind=kind):
                v = self.results[n]["answers"][key][kind]
                fields = ("runs", "seconds", "ms", "rows", "same", "ok", "gained",
                          "lost", "tokens", "folds", "hits")
                self.assertEqual(tuple(v[k] for k in fields), expected)
                self.assertEqual(v["rows"], (24 if kind == "python" else 12)*n)
                base = self.results[n]["answers"]["base4-"][kind]
                self.assertEqual(base["ok"]+v["gained"]-v["lost"], v["ok"])

    def test_edges(self):
        for n in (2, 4):
            self.assertEqual(self.results[n]["edges"], EDGES[n])

    def test_no_retries_after_readiness(self):
        for slots, mode, length, counts, batches, faster, times, delta in (
            (2, "fixed", 512, [[0,0],[0,0]], 60, 60, [28.916,17.193], 40.43),
            (2, "fixed", 4096, [[0,0],[1,0]], 30, 30, [14.965,13.789], 7.59),
            (2, "fresh", 512, [[0,0],[0,0]], 60, 58, [27.704,17.335], 36.16),
            (2, "fresh", 4096, [[0,0],[0,0]], 60, 53, [30.678,27.74], 10.4),
            (2, "keep", 512, [[0,0],[0,0]], 60, 59, [26.096,16.765], 38.2),
            (2, "keep", 4096, [[0,0],[0,0]], 60, 60, [29.997,26.977], 9.98),
            (4, "fixed", 512, [[0,0],[0,0]], 60, 59, [29.616,20.608], 32.64),
            (4, "fixed", 4096, [[0,0],[0,1]], 30, 28, [19.416,16.793], 13.66),
            (4, "fresh", 512, [[0,0],[0,0]], 60, 58, [29.35,20.56], 32.77),
            (4, "fresh", 4096, [[0,0],[0,0]], 60, 57, [39.743,33.684], 16.54),
            (4, "keep", 512, [[0,0],[0,0]], 60, 60, [29.568,19.629], 37.66),
            (4, "keep", 4096, [[0,0],[0,0]], 60, 60, [38.656,32.066], 16.65),
        ):
            with self.subTest(mode=mode, slots=slots, length=length):
                pair = self.results[slots][mode][length]
                d = pair[""]["clean"]
                self.assertEqual(d, dict(retries=counts, batches=batches, faster=faster, seconds=times, delta=delta))
                self.assertEqual(d["batches"], 30 * sum(not any(c) for c in counts))
                if batches == 60:
                    self.assertEqual(d["delta"], pair[""]["delta"])
                    self.assertEqual(times, [pair[v]["seconds"] for v in ("base4-", "")])

    def test_do_not_subtract_an_estimated_retry(self):
        q = probe["workload_retries"]
        self.assertEqual(q(dict(connect_retries=2, startup_connect_retries=2)), 0)
        with self.assertRaisesRegex(ValueError, "Unclassified retry"):
            q(dict(connect_retries=1))
        with self.assertRaisesRegex(ValueError, "Invalid handshake count"):
            q(dict(connect_retries=1, startup_connect_retries=2))
        retried = dict(connect_retries=1, startup_connect_retries=0)
        clean = probe["clean_pairs"]([retried, {}], [{}, retried])
        self.assertEqual(clean["batches"], 0)
        self.assertIsNone(clean["delta"])

    def test_combined_wall_times_for_dual_and_quad(self):
        for slots, expected in (
            (0, {"batches": 720, "faster": 699, "seconds": [380.882, 371.381, 293.585], "save_pct": 22.92, "control_pct": 20.95, "clean_batches": 660, "clean_faster": 642, "clean_seconds": [344.705, 263.139], "clean_pct": 23.66, "first": 2902, "rows": 2952}),
            (2, {"batches": 360, "faster": 348, "seconds": [174.779, 170.472, 133.692], "save_pct": 23.51, "control_pct": 21.58, "clean_batches": 330, "clean_faster": 320, "clean_seconds": [158.356, 119.799], "clean_pct": 24.35, "first": 984, "rows": 984}),
            (4, {"batches": 360, "faster": 351, "seconds": [206.103, 200.909, 159.893], "save_pct": 22.42, "control_pct": 20.42, "clean_batches": 330, "clean_faster": 322, "clean_seconds": [186.349, 143.34], "clean_pct": 23.08, "first": 1918, "rows": 1968}),
        ):
            subset = self.results if slots == 0 else {slots: self.results[slots]}
            with self.subTest(slots=slots):
                self.assertEqual(probe["aggregate"](subset), expected)

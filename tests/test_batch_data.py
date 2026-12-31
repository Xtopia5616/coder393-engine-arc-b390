"""Recompute the fixed-shape B390 comparisons including controls and warmup."""
import json
from pathlib import Path
from statistics import median
import unittest

from scripts import batch_probe

ROOT = Path(__file__).resolve().parents[1] / "benchmarks" / "b390-parallel"
DATA = ROOT / "gemm"
HITS = {"b390_cmi8_16", "b390_cmi8_32", "b390_q3k_cmi8_16", "b390_q3k_cmi8_32"}


def read(name):
    return json.loads((DATA / (name+".json")).read_bytes())


def elapsed(trials):
    samples = {w: [] for w in batch_probe.WIDTHS}
    for d in trials:
        _, _, timings = batch_probe.summarize(d)
        for width, values in timings.items():
            samples[width].extend(values)
    groups = ((8, 33), (14, 16), (17, 20, 24, 28, 31, 32), batch_probe.WIDTHS)
    return tuple(round(median(t for w in group for t in samples[w]), 2) for group in groups)


class BatchDataTest(unittest.TestCase):
    def test_alternating_microbenchmarks(self):
        for kind, expected in (
            ("iq3s", (
                (742.6, 676, 7.4), (708.2, 686.7, 4.5), (718.9, 664.7, 6.5),
                (721.8, 693.7, 5.8), (1053.3, 705.2, 32), (1076.2, 744.4, 31.6),
                (1085.2, 707.9, 32.3), (1083.7, 736.9, 32.8), (1118.9, 756.5, 32.3),
                (1113.5, 769.1, 32),
            )),
            ("q3k", (
                (853.9, 805.2, 6.3), (883.9, 824.8, 6), (889.8, 828.2, 5.9),
                (896.1, 840.2, 5.4), (1153.7, 934.8, 19.7), (1147.8, 908.7, 21.3),
                (1139.2, 922.5, 20.9), (1175.6, 929.3, 21.4), (1163.3, 943.6, 20.7),
                (1170.9, 929.5, 20.5),
            )),
        ):
            data = read(kind)
            self.assertEqual(data["columns"], ["pass", "width", "round", "stock_us", "selected_us", "selected_first"])
            self.assertEqual((data["op"], data["passes"], data["pairs"], data["repeats"]), (kind, 2, 12, 14))
            samples = data["timings"]
            self.assertEqual(len(samples), 240)
            widths = (9, 12, 14, 16, 17, 20, 24, 28, 31, 32)
            for n, summary in zip(widths, expected, strict=True):
                rows = [r for r in samples if r[1] == n]
                self.assertEqual([(r[0], r[2]) for r in rows], [(p, i) for p in range(2) for i in range(12)])
                self.assertTrue(all(0 < min(a, b) <= max(a, b) < 10000 and order in (0, 1)
                                    for _, _, _, a, b, order in rows))
                self.assertTrue(all(x[-1] != y[-1] for x, y in zip(rows[::2], rows[1::2], strict=True)))
                self.assertEqual((round(median(r[3] for r in rows), 1),
                                  round(median(r[4] for r in rows), 1),
                                  round(median(100*(1-r[4]/r[3]) for r in rows), 1)), summary)

    def test_abba_controls(self):
        files = read("iq-batch4-1")["files"]
        base = json.loads((ROOT / "rc5" / "rc5-resident.json").read_bytes())["files"]
        self.assertEqual(len(files), 9)
        self.assertEqual(files.keys(), base.keys())
        self.assertEqual({f for f in base if files[f] != base[f]}, {"ggml-vulkan.dll"})
        for n, live, prior_ms, new_ms in (
            (2, False, (409.02, 342.79, 384.72, 377.78), (379.63, 335.97, 358.42, 355.68)),
            (2, True, (387.94, 321.56, 354.87, 349.84), (359.24, 311.85, 337.63, 333.51)),
            (4, False, (416.59, 389.84, 429.91, 421.68), (416.21, 385.65, 410.81, 406)),
            (4, True, (376.99, 337.1, 376.8, 371.27), (368.43, 324.41, 355.77, 348.48)),
        ):
            suffix = "-live" if live else ""
            control, selected = [[read(f"{tag}-batch{n}-{i}{suffix}") for i in (1, 2)]
                                 for tag in ("stock", "iq")]
            for i, d in enumerate(control+selected):
                self.assertEqual(d["files"], files)
                self.assertEqual(d["runtime"], "1.1.0-rc.5-iq-m")
                self.assertEqual((d["slots"], d["checkpoints"], d["rounds"]), (n, 0, 9))
                self.assertEqual((d["keep_idle"], d["no_batch_gemm"]), (live, i < 2))
                self.assertGreaterEqual(d["min_free_mib"], 256)
                trace = d["dispatch"]
                self.assertEqual(set(trace["batch_gemm"]), set() if i < 2 else HITS)
                count = 0 if live else 100*(n-1)
                self.assertEqual((trace["saves"], trace["restores"], trace["retained"]), (count, count, 0))
            for r in batch_probe.compare(control+selected):
                self.assertEqual(r["rows"], n*101)
                self.assertEqual(r["same_slot"], r["rows"])
                self.assertEqual(r["same_first"], r["rows"])
                self.assertEqual(r["same_top6"], r["rows"])
            self.assertEqual(elapsed(control), prior_ms)
            self.assertEqual(elapsed(selected), new_ms)

    def test_idle_baseline(self):
        files = json.loads((ROOT / "rc5" / "rc5-resident.json").read_bytes())["files"]
        for n, checkpoints, before, after, first, top in (
            (2, 0, (392.25, 365.47, 401.35, 392.38), (368.79, 342.6, 374.68, 370.59), 202, 202),
            (2, 6, (482.97, 521.59, 578.89, 558.05), (439.77, 483.18, 541.91, 525.31), 202, 202),
            (4, 0, (430.45, 421.61, 450.07, 443.99), (378.32, 355.99, 399.09, 393.66), 404, 107),
            (4, 6, (562.86, 438.38, 657.26, 638.94), (505.61, 398.04, 620.82, 601.52), 404, 104),
        ):
            tag = f"ref-batch{n}-1"
            tail = "-ctx" if checkpoints else ""
            ds = [read(tag+live+tail) for live in ("", "-live")]
            for i, d in enumerate(ds):
                self.assertEqual(d["files"], files)
                self.assertEqual((d["slots"], d["checkpoints"], d["rounds"]), (n, checkpoints, 9))
                self.assertEqual(d["keep_idle"], bool(i))
                self.assertGreaterEqual(d["min_free_mib"], 256)
            pair = batch_probe.compare(ds)[1]
            self.assertEqual(pair["rows"], n*101)
            self.assertEqual((pair["same_first"], pair["same_top6"]), (first, top))
            self.assertEqual((elapsed(ds[:1]), elapsed(ds[1:])), (before, after))

"""Recompute timings and check the isolated decode shader comparison."""
from pathlib import Path
import json
from statistics import median
import unittest

from scripts import resident

ROOT = Path(__file__).resolve().parents[1] / "benchmarks" / "b390-parallel"
DATA = ROOT / "decode-probes"


def read(n, variant, seq):
    return json.loads((DATA / f"spans{n}-{variant}-{seq}.json").read_bytes())


class DecodeStudy(unittest.TestCase):
    def test_single_library_change(self):
        base = json.loads((ROOT / "rc5" / "rc5-resident.json").read_bytes())["files"]
        self.assertEqual(len(base), 9)
        tests = {}
        for n in (2, 4):
            for variant in ("ref", "a"):
                for seq in (1, 2):
                    data = read(n, variant, seq)
                    files = data["files"]
                    self.assertEqual(files, tests.setdefault(variant, files))
                    self.assertEqual(set(files), set(base))
                    self.assertEqual({k for k in files if files[k] != base[k]},
                                     {"ggml-vulkan.dll"} if variant == "a" else set())
                    self.assertEqual(data["runtime"], "1.1.0-rc.5" + ("-spans-a" if variant == "a" else ""))
                    self.assertEqual((data["slots"], data["length"], data["rounds"]), (n, 32768//n, 3))
                    self.assertEqual((data["ctx"]*n, data["target"]), (131072, "spellbreak"))
                    self.assertTrue(data["dispatch"]["compact_prefill"])
                    self.assertGreaterEqual(data["min_free_mib"], 256)
                    self.assertFalse(data["batch_widths"])
                    self.assertEqual(data["cache_ram_mib"], 1024)
                    self.assertEqual(data["dispatch"]["deferred_batches"], 0)

    def test_unchanged_fixed_suffixes(self):
        for n in (2, 4):
            ds = [read(n, v, i) for v in ("ref", "a") for i in (1, 2)]
            expected = [12, 5, 9, 5] if n == 2 else [24, 9, 11, 13]
            for pair, matches in zip(resident.compare(ds), expected, strict=True):
                self.assertEqual(pair["same_output"], matches)
                self.assertEqual(pair["same_initial"], n)
                self.assertEqual(pair["fixed"], n*15)
                self.assertEqual(pair["same_top6"], pair["fixed"])
                self.assertEqual(pair["generated"], n*6)

    def test_account_for_all_timed_generations(self):
        for n, version, elapsed, accepted, proposed in (
            (2, "ref", (3100, 4723), (564, 552), (1058, 1030)),
            (2, "a", (2783, 4974), (561, 543), (1074, 1072)),
            (4, "ref", (2793, 6982), (1146, 1124), (1956, 1976)),
            (4, "a", (2753, 7114), (1134, 1122), (2028, 1982)),
        ):
            for key, ms, hits, offered in zip(("single", "all"), elapsed, accepted, proposed, strict=True):
                cases = [b for i in (1, 2) for b in read(n, version, i)["cases"]
                         if b["group"] == key and b["turn"] >= 0]
                rows = [r for b in cases for r in b["rows"]]
                self.assertEqual(len(rows), n*6)
                self.assertEqual(round(median(b["ms"] for b in cases)), ms)
                self.assertEqual(sum(r["accepted"] for r in rows), hits)
                self.assertEqual(sum(r["proposed"] for r in rows), offered)

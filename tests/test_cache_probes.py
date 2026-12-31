"""Keep the rejected policy's regression visible when comparing later runtimes."""
import json
from pathlib import Path
import unittest

from scripts import cache_rotation, report_parallel

ROOT = Path(__file__).resolve().parents[1] / "benchmarks" / "b390-parallel"
DATA = ROOT / "cache-probes"


def load(tag):
    return json.loads((DATA / (tag + ".json")).read_bytes())


class PressureTrial(unittest.TestCase):
    def test_only_one_test_library(self):
        base = json.loads((ROOT / "rc5" / "rc5-resident.json").read_bytes())["files"]
        files = load("pc-desk4-512")["files"]
        self.assertEqual(set(files), set(base))
        self.assertEqual({name for name in files if files[name] != base[name]}, {"llama-server-impl.dll"})
        paths = list(DATA.glob("*.json"))
        self.assertEqual(len(paths), 10)
        for p in paths:
            d = load(p.stem)
            self.assertEqual(d["files"], files)
            self.assertTrue(d["complete"])
            self.assertEqual(d["runtime"], "1.1.0-rc.5-cache-a")
            self.assertEqual(d["no_cache_trim"], p.name.startswith("pco-"))
            self.assertGreaterEqual(d["min_free_mib"], 256)
            self.assertTrue(d["dispatch"]["compact_prefill"])

    def test_hit_and_edit_regression(self):
        for tag, off, on, exact in (
            ("rotate2-small", (23601, 6, 49242, 12, 0), (1294, 18, 51, 0, 3), 18),
            ("rotate2-tail", (25334, 5, 55874, 13, 0), (34843, 0, 73827, 0, 19), 18),
            ("rotate4-normal", (54273, 7, 119307, 29, 0), (2329, 36, 99, 0, 9), 29),
            ("rotate4-change", (61436, 6, 126458, 30, 0), (71554, 1, 144433, 0, 40), 29),
        ):
            rows = cache_rotation.compare([load("pco-"+tag), load("pc-"+tag)])
            for r, expected in zip(rows, (off, on)):
                self.assertEqual((round(r["return_ms"]), sum(r["hits"]), sum(r["recomputed"]), r["evicted"],
                                  r["trimmed_points"]), expected)
            self.assertEqual(rows[1]["returns"]["same_first"], exact)
            self.assertEqual(rows[1]["returns"]["same_top6"], 0)

    def test_chat_failures(self):
        for name, grade, fresh in [("pco", 22, 23274), ("pc", 21, 351)]:
            d = load(name+"-desk4-512")
            s = report_parallel.compare([d])["runs"][0]
            self.assertEqual((s["passed"], s["checked"]), (grade, 24))
            cases = [b for b in d["batches"] if b["repeat"] >= 0]
            self.assertEqual({failure for b in cases for failure in b["failed"]}, {"chat-work-invoice"})
            self.assertEqual(sum(r["prompt"] for b in cases for r in b["rows"]), fresh)

"""Reproduce paired tables and guard their provenance without a live model."""
import json
from pathlib import Path
import unittest

from scripts import report_parallel
from scripts.concurrency import GROUPS


DATA = Path(__file__).resolve().parents[1] / "benchmarks" / "b390-parallel"
ORDER = ["short", "code", "edit", "chat", "generate", "four", "mixed", "isolate4", "prefix4", "long", "follow"]


class BenchmarkDataTests(unittest.TestCase):
    def test_rc3_raw_histories_keep_empty_answers_and_distinguish_stop_reasons(self):
        runs = [json.loads((DATA/"rc3"/f"work-{n}.json").read_bytes()) for n in (1,2,4)]
        report = report_parallel.compare(runs)
        self.assertEqual([r["passed"] for r in report["runs"]], [9, 5, 6])
        empty = []
        for run in runs:
            for b in run["batches"]:
                self.assertEqual([r["cached"]+r["prompt"] for r in b["rows"]], [4377,4423,4303,4539])
                if b["repeat"]>=0:
                    empty.extend(r for r in b["rows"] if r["first_ms"] is None)
        self.assertEqual(sum(r["stop_marker"]=="newline" for r in empty), 14)
        self.assertEqual([r["name"] for r in empty if r["stop"]=="eos"], ["work-market"])
        self.assertEqual(len(empty), 15)
        self.assertTrue(all(r["ok"] is False and r["n"]==1 for r in empty))

    def test_rc3_repeated_suffix_baseline(self):
        run = json.loads((DATA/"rc3"/"repeat-2.json").read_bytes())
        batches = run["batches"]
        self.assertEqual(len(batches), 26)
        hits = [min(row["cached"] for row in b["rows"]) for b in batches if b["group"]=="follow"]
        self.assertEqual(hits[:2]+hits[-1:], [9496,9495,9473])
        failures = [name for b in batches if b["repeat"]>=0 for name in b["failed"]]
        self.assertEqual(failures, ["key2"]*6)

    def test_paired_reports(self):
        expected = {
            "rc1": ([72, 69, 71], [["key2"], ["key2"], []], [17.114, 13.677, 11.065]),
            "rc2": ([72, 71, 72], [[], [], ["audio_upload"]], [16.203, 12.946, 10.597]),
            "rc3": ([72, 70, 70], [[], [], ["key2"]], [16.306, 13.294, 10.066]),
            "rc4": ([72, 71, 72], [[], ["key2"], []], [17.222, 13.001, 11.563]),
        }
        for label, (passed, warm, four) in expected.items():
            with self.subTest(label=label):
                runs = [json.loads((DATA/label/f"slots-{n}.json").read_text(encoding="utf8")) for n in (1,2,4)]
                if label != "rc1":
                    self.assertEqual(runs[0]["files"], runs[1]["files"])
                self.assertEqual(runs[1]["files"], runs[2]["files"])
                report = report_parallel.compare(runs)
                self.assertEqual(report["target"], "spellbreak")
                self.assertEqual(report["total_ctx"], 131072)
                for i, run in enumerate(report["runs"]):
                    self.assertEqual(run["slots"], 2**i)
                    self.assertEqual(run["repeats"], 3)
                    self.assertEqual(run["warmup_failed"], warm[i])
                    self.assertGreaterEqual(run["min_free_mib"], 256)
                    groups = run["groups"]
                    self.assertEqual(list(groups), ORDER)
                    self.assertEqual(sum(row["passed"] for row in groups.values()), passed[i])
                    self.assertEqual(sum(row["checked"] for row in groups.values()), 72)
                    self.assertEqual(sum(row["ungraded"] for row in groups.values()), 18)
                    self.assertEqual(round(groups["four"]["wall_s"],3), four[i])
                    if label=="rc4":
                        self.assertEqual(run["runtime"],"1.1.0-rc.4")
                        self.assertEqual(groups["four"]["speedup"] is None,i==1)
                        self.assertEqual(groups["four"]["failed"],["audio_upload"] if i==1 else [])
                        self.assertEqual(groups["follow"]["passed"],6)
                    batches = runs[i]["batches"]
                    self.assertEqual([(b["repeat"],b["group"]) for b in batches],
                                     [(repeat,name) for repeat in (-1,0,1,2) for name in ORDER])
                    for b in batches:
                        self.assertEqual([r["name"] for r in b["rows"]], list(GROUPS[b["group"]]))
                        self.assertAlmostEqual(max(r["end_ms"] for r in b["rows"])/1000,b["wall_s"],places=5)
                        for r in b["rows"]:
                            for field in ("request","output"):
                                self.assertRegex(r[field],r"^[0-9a-f]{64}$")
                            self.assertLessEqual(r["accepted"], r["proposed"])
                            self.assertGreater(r["n"],0)


if __name__ == "__main__":
    unittest.main()

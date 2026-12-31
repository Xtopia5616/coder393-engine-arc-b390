"""Reproduce paired tables and guard their provenance without a live model."""
import json
from pathlib import Path
import unittest

from scripts import report_parallel
from scripts.concurrency import GROUPS


DATA = Path(__file__).resolve().parents[1] / "benchmarks" / "b390-parallel"
ORDER = ["short", "code", "edit", "chat", "generate", "four", "mixed", "isolate4", "prefix4", "long", "follow"]


class BenchmarkDataTests(unittest.TestCase):
    def test_rc4_rolling_histories_restore_only_exact_system_prefixes(self):
        folder = DATA/"rc4"
        runs = [json.loads((folder/(name+".json")).read_bytes()) for name in ("fold-2-evict", "fold-2", "fold-4")]
        self.assertEqual([r["evict_system"] for r in runs], [True, False, False])
        report = report_parallel.compare(runs)
        self.assertFalse(report["ok"])
        self.assertTrue(report_parallel.compare(runs[1:])["ok"])
        for raw, result, count, ms in zip(runs,report["runs"],(0,2,4),(3465.3,478.3,675.2)):
            self.assertEqual(raw["files"], runs[0]["files"])
            self.assertEqual(raw["runtime"], "1.1.0-rc.4")
            self.assertGreaterEqual(raw["min_free_mib"],256)
            self.assertEqual(result["checks"]["fold_probe"], bool(count))
            f = result["fold"]
            self.assertEqual((f["common"],f["cached"],f["restored"]),(1173*raw["slots"],1170*count,count))
            self.assertEqual(round(f["prompt_ms"],1),ms)
            self.assertEqual(f["changed_max"],41)
        control = runs[0]["fold_probe"]
        control["ok"] = True
        with self.assertRaisesRegex(ValueError, "Fold summary"):
            report_parallel.compare(runs)
        control["ok"] = False
        sample = runs[1]["fold_probe"]["batches"][11]["rows"][1]
        sample["cached"] = 42
        with self.assertRaisesRegex(ValueError, "Invalid fold prefix"):
            report_parallel.compare(runs)
        sample.update(cached=0,request="0"*64)
        with self.assertRaisesRegex(ValueError, "Fold input changed"):
            report_parallel.compare(runs)

    def test_rc4_growth_crosses_sliding_window_and_each_fork_keeps_its_final_token(self):
        folder = DATA/"rc4"
        files = json.loads((folder/"slots-2.json").read_bytes())["files"]
        lengths = [192,384,1024,1536,2047,2048,2049,2210,2816]
        for slots in (2,4):
            d = json.loads((folder/f"growth-{slots}.json").read_bytes())
            self.assertTrue(report_parallel.compare([d])["ok"])
            self.assertEqual((d["files"],d["slots"]),(files,slots))
            batches = d["growth"]["batches"]
            self.assertEqual([b["length"] for b in batches], lengths)
            for previous, b in zip([0]+lengths,batches):
                self.assertEqual(b["expected_cached"],previous)
                self.assertEqual([r["slot"] for r in b["rows"]],list(range(slots)))
                for r in b["rows"]:
                    self.assertTrue(r["ok"])
                    self.assertEqual((r["cached"],r["prompt"],r["n"]),(previous,b["length"]-previous,1))
            forks = d["prefix_probe"]["batches"]
            self.assertEqual(len(forks),2)
            for fork in forks:
                rows = fork["rows"]
                self.assertEqual(sorted(r["slot"] for r in rows),list(range(slots)))
                self.assertEqual(fork["threshold"],min(r["total"] for r in rows)-1)
                self.assertTrue(fork["ok"])
                self.assertEqual(sum(r["cached"]<fork["threshold"] for r in rows),1)
                self.assertTrue(all(0<r["prompt"]==r["total"]-r["cached"] for r in rows))

    def test_rc4_staggered_runs_measure_overlapping_streams_and_same_cold_requests(self):
        folder = DATA/"rc4"
        files = json.loads((folder/"slots-2.json").read_bytes())["files"]
        expected = {
            "2-512": (785, 5059), "2-256": (1335, 9184), "2-128": (1076, 14019),
            "4-512": (880, 6002), "4-256": (1061, 8043), "4-128": (1022, 15174),
            "2-512-b": (866, 5267), "2-256-b": (984, 7080),
            "2-768": (3391, 7047), "2-1024": (4740, 7523),
            "4-768": (3162, 7204), "4-1024": (4470, 7448),
        }
        requests = {}
        outcomes = [0,0,0]
        for name, times in expected.items():
            with self.subTest(name=name):
                d = json.loads((folder/("stagger-"+name+".json")).read_bytes())
                slots, size = map(int, name.split("-")[:2])
                self.assertEqual((d["slots"],d["batch_size"],d["files"]), (slots,size,files))
                self.assertEqual(d.get("ub512_mode",1), 1 if size<=512 else 2)
                bursts = d["staggered"]["batches"]
                self.assertEqual(len(bursts),6)
                for b in bursts:
                    for r in b["rows"]:
                        # The serialized request includes id_slot. The arriving
                        # request moves from slot 1 to slot 3 in the wider run.
                        key = (r["name"],r["slot"])
                        self.assertEqual(r["request"],requests.setdefault(key,r["request"]))
                        self.assertEqual(r["cached"],0)
                        self.assertLessEqual(r["offset_ms"], r["end_ms"])
                    self.assertEqual(b["rows"][-1]["prompt"],2972 if b["follower"]=="prefix0" else 177)
                report = report_parallel.compare([d])
                self.assertTrue(report["ok"])
                result = report["runs"][0]["staggered"]
                for follower, row in result.items():
                    self.assertEqual((row["runs"],row["overlapping"],row["passed"]),(3,3,3))
                    self.assertEqual(row["correct"],row["checked"])
                    self.assertEqual(row["checked"]+row["ungraded"],3*slots)
                    for i, field in enumerate(("passed","correct","ungraded")):
                        outcomes[i] += row[field]
                long = result["prefix0"]
                self.assertEqual((round(long["max_gap_ms"]),round(long["follower_first_ms"])),times)
        self.assertEqual(outcomes,[72,123,81])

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

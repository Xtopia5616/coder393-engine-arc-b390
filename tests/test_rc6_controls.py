"""Recheck live service controls from saved reports, including failures."""
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parents[1]/"benchmarks/b390-parallel/rc6"
service = runpy.run_path(str(HERE/"controls.py"))
read = service["read"]
BURSTS = {
    "boundary2": (2, 2, []),
    "boundary4": (2, 2, []),
    "dense": (6, 6, []),
    "health2": (6, 6, []),
    "health4": (6, 6, []),
    "history2-513-primed": (2, 2, []),
    "history2-7-primed": (2, 2, []),
    "original": (8, 8, []),
    "peer2-137": (2, 2, []),
    "peer2-513": (2, 2, []),
    "peer2-7": (2, 2, []),
    "peer4-513": (2, 2, []),
    "peer4-67": (1, 2, ["ids"]),
    "peer4-7": (2, 2, []),
    "stagger2": (6, 6, []),
    "stagger4": (6, 6, []),
}


class CandidateControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = service["controls"]()

    def test_smoke_grades_independent_of_diagnostics(self):
        self.assertEqual({t for t, v in self.rows.items() if "checked" in v}, set(BURSTS))
        for tag, (passed, checked, failed) in BURSTS.items():
            with self.subTest(tag=tag):
                row = self.rows[tag]
                self.assertEqual((row["passed"], row["checked"], row["failed"]), (passed, checked, failed))
                self.assertEqual(passed + len(failed), checked)
                self.assertTrue(all(row["checks"].values()), row["checks"])

    def test_neighbour_groups_do_not_overwrite_strict_task_grades(self):
        from scripts.compare import digest
        from scripts.concurrency import CASES

        sample = read("rc6-peer4-67")
        results = service["check_one"]("peer4-67", sample)
        self.assertEqual((results["passed"], results["checked"]), (1, 2))
        self.assertEqual((results["groups_passed"], results["groups"]), (16, 16))
        row, = [r for b in sample["batches"] for r in b["rows"] if r["ok"] is False]
        self.assertEqual(row["name"], "ids")
        self.assertEqual(row["output"], digest((CASES["ids"][3] + "。").encode()))

    def test_cancellation_and_boundary(self):
        for n in (2, 4):
            a = self.rows[f"health{n}"]
            b = self.rows[f"boundary{n}"]
            self.assertEqual(set(a["checks"]), {"probe", "prefix_probe", "growth", "fold_probe",
                                                "cancellation", "cold_cancellation"})
            self.assertEqual((a["restored"], b["boundary"]), (n, n))
            for d in (a, b):
                self.assertEqual((d["limits"], d["codes"]), (16, 3*n))

    def test_disk_and_pinned_histories(self):
        for n in (2, 4):
            d = self.rows[f"disk{n}"]
            self.assertGreater(d["loads"], 0)
            self.assertEqual((d["cold"][-1], d["warm"][-1]), (0, 0))
            self.assertLess(d["warm"][1], d["cold"][1])
            pinned = self.rows[f"pinned{n}"]
            self.assertEqual([pinned[k] for k in ("initial", "fixed", "generated")],
                             {"2":[2,30,12],"4":[4,60,24]}[str(n)])

    def test_pieces_end_in_the_middle_of_a_character(self):
        for n in (1, 2, 4):
            self.assertEqual(self.rows[f"bytes{n}"], dict(ascii=n, partial=n, complete=n))

    def test_mixed_admission(self):
        expected = [
            {"rows": 14, "off": {"saves": 6, "restores": 6, "retained": 0}, "on": {"saves": 3, "restores": 3, "retained": 3}, "same": {"slot": 14, "cached": 14, "output": 14, "top": 14}},
            {"rows": 28, "off": {"saves": 18, "restores": 18, "retained": 0}, "on": {"saves": 9, "restores": 9, "retained": 9}, "same": {"slot": 25, "cached": 28, "output": 27, "top": 7}},
        ]
        for n, values in zip((2, 4), expected, strict=True):
            self.assertEqual(self.rows[f"admit{n}"], values)

    def test_neighbours_include_all_slots_and_steps(self):
        count = 0
        for name, v in self.rows.items():
            if not name.startswith(("peer", "history", "together", "warm")):
                continue
            with self.subTest(name=name):
                self.assertTrue(v["ok"])
                self.assertEqual(v["missing"], [])
                self.assertGreater(v["groups"], 0)
                self.assertEqual(v["groups"], v["groups_passed"])
                self.assertEqual((v["rows"], v["groups"], v["exact"], v["max_spread"]),
                                 EXPECTED_ISOLATION[name])
                count += 1
        self.assertEqual(count, 12)

    def test_mixed_stream_schedules(self):
        for n in (2, 4):
            streams = self.rows[f"stagger{n}"]["streams"]
            self.assertEqual(set(streams), {"prefix0", "audio_upload"})
            for r in streams.values():
                self.assertEqual((r["runs"], r["overlapping"], r["passed"]), (3, 3, 3))
                self.assertEqual(r["leaders"], r["tails_with_gaps"])
                self.assertEqual(r["checked"], r["correct"])

    def test_drop_one_slot_or_change_the_history(self):
        d = read("rc6-history2-7-primed")
        row = d["peers"]["samples"][0]
        row["lengths"][1-row["slot"]] += 1
        with self.assertRaisesRegex(ValueError, "Different peer"):
            service["peers"](d, 7, True)
        d = read("rc6-warm4")
        d["processes"][0]["restored_slots"].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete reload"):
            service["warm"](d, False)


EXPECTED_ISOLATION = {
    "warm2": (54, 18, 18, 0),
    "together2": (72, 24, 24, 0),
    "peer2-7": (40, 8, 8, 0),
    "peer2-137": (40, 8, 8, 0),
    "peer2-513": (40, 8, 8, 0),
    "warm4": (144, 36, 36, 0),
    "together4": (192, 48, 48, 0),
    "peer4-7": (112, 16, 16, 0),
    "peer4-67": (112, 16, 16, 0),
    "peer4-513": (112, 16, 16, 0),
    "history2-7-primed": (20, 4, 4, 0),
    "history2-513-primed": (20, 4, 4, 0),
}

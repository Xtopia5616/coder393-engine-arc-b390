"""Boundary evidence and multi-step independent requests."""
import json
from pathlib import Path
import unittest

from scripts import turn_edges, turn_work

ROOT = Path(__file__).resolve().parents[1] / "benchmarks" / "b390-parallel" / "turns"


def get(tag):
    return json.loads((ROOT/(tag+".json")).read_bytes())


class Boundaries(unittest.TestCase):
    def test_turn_boundaries(self):
        for n in (2, 4):
            groups = {}
            for off in (True, False):
                tag = f"cq{n}-edges-" + ("off" if off else "on")
                with self.subTest(tag=tag):
                    d = get(tag)
                    self.assertIs(d["off"], off)
                    self.assertEqual(d["slots"], n)
                    self.assertEqual(d["files"], get(f"cq{n}-on")["files"])
                    actual = turn_edges.verify(d)
                    self.assertEqual(actual, d["folded"])
                    self.assertEqual(actual, 0 if off else 9 if n == 2 else 19)
                    groups[off] = [r for b in d["cases"] for r in b["rows"]]
            samples = list(zip(groups[True], groups[False], strict=True))
            self.assertTrue(all(a["input"] == b["input"] for a,b in samples))
            self.assertEqual(sum(a["output"] == b["output"] for a,b in samples),
                             24 if n == 2 else 48)

    def test_over_budget(self):
        d = get("cq2-edges-on")
        b = next(b for b in d["cases"] if b["step"] == "over")
        b["rows"][0]["folded"] = 5
        with self.assertRaisesRegex(ValueError, "Unexpected fold"):
            turn_edges.verify(d)

    def test_stray_log_event(self):
        cases = [dict(rows=[dict(slot=2)])]
        text = "slot: id  2 | task 80 | processing task, is_child = 0\n"
        text += "slot: id  2 | task 82 | B390 short turn suffix=9\n"
        with self.assertRaisesRegex(ValueError, "Unexpected task"):
            turn_edges.markers(text, cases)

    def test_duplicate_event(self):
        cases = [dict(rows=[dict(slot=2)])]
        text = "slot: id  2 | task 80 | processing task, is_child = 0\n"
        text += "slot: id  2 | task 80 | B390 short turn suffix=9\n"*2
        with self.assertRaisesRegex(ValueError, "Repeated fold"):
            turn_edges.markers(text, cases)


class Edits(unittest.TestCase):
    def test_replay_work(self):
        for n in (2, 4):
            trials = [get(f"cq{n}-work-"+end) for end in ("off", "on")]
            for i, d in enumerate(trials):
                with self.subTest(n=n, index=i):
                    self.assertEqual(d["slots"], n)
                    self.assertEqual(d["files"], get(f"cq{n}-on")["files"])
                    self.assertEqual(turn_work.verify(d), d["summary"])
                    self.assertEqual(d["off"], i == 0)
                    self.assertEqual(d["summary"]["python"]["total"], 12*n)
                    self.assertEqual(d["summary"]["chat"]["total"], 6*n)
                    self.assertEqual(d["summary"]["python"]["matches"],
                                     (24, 24)[i] if n == 2 else (48, 48)[i])
                    self.assertEqual(d["summary"]["chat"]["matches"],
                                     (12, 12)[i] if n == 2 else (24, 24)[i])
            aa, bb = ([row["input"] for b in d["cases"] for row in b["rows"]] for d in trials)
            self.assertEqual(aa, bb)

    def test_reject_output_score_change(self):
        d = get("cq2-work-on")
        r = d["cases"][-1]["rows"][0]
        r["ok"] = not r["ok"]
        with self.assertRaisesRegex(ValueError, "Invalid result"):
            turn_work.verify(d)

    def test_reject_input_change(self):
        d = get("cq4-work-off")
        d["cases"][0]["rows"][3]["input"] = "0"*64
        with self.assertRaisesRegex(ValueError, "Wrong slot or input"):
            turn_work.verify(d)

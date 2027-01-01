"""Keep the changed history separate from unaffected, equally placed requests."""
import json
from pathlib import Path
import runpy
import unittest

ROOT = Path(__file__).resolve().parents[1]/"benchmarks/b390-parallel/rc6"
study = runpy.run_path(str(ROOT/"compare_layout.py"))
read = study["read"]

EXPECTED = {
    "repeat-off": ([0,3,1,2], 2, 545, 32, 32, 0.001879, 18, 18, [28,28,28,28]),
    "a0-off": ([0,3,1,2], 2, 545, 32, 32, 0.001879, 18, 18, [21,21,21,21]),
    "a1-off": ([0,3,1,2], 2, 545, 32, 32, 0.001879, 18, 18, [21,21,21,21]),
    "a2-off": ([0,3,1,2], 2, 545, 29, 29, 0.552828, 18, 18, [21,21,21,21]),
    "a3-off": ([0,3,1,2], 2, 545, 32, 32, 0.001879, 18, 18, [21,21,21,21]),
    "old-off": ([0,3,1,2], 2, 545, 32, 32, 0.001879, 18, 18, [28,28,28,28]),
    "hold-off": ([0,1,2,3], 2, 545, 29, 29, 0.367662, 0, 0, [28,25,22,5]),
    "hold-a3-off": ([0,1,2,3], 2, 545, 29, 29, 0.367662, 0, 0, [21,21,21,21]),
    "repeat-on": ([0,1,2,3], 2, 545, 32, 29, 0.094862, 9, 9, [28,28,28,28]),
    "a0-on": ([0,1,2,3], 2, 545, 32, 29, 0.094862, 9, 9, [21,21,21,21]),
    "a1-on": ([0,1,2,3], 2, 545, 32, 29, 0.094862, 9, 9, [21,21,21,21]),
    "a2-on": ([0,1,2,3], 2, 545, 29, 29, 0.27734, 9, 9, [21,21,21,21]),
    "a3-on": ([0,1,2,3], 2, 545, 32, 29, 0.094862, 9, 9, [21,21,21,21]),
    "old-on": ([0,1,2,3], 2, 545, 32, 29, 0.094862, 9, 9, [28,28,28,28]),
    "hold-on": ([0,1,2,3], 2, 545, 29, 29, 0.367662, 0, 0, [28,28,26,8]),
    "hold-a3-on": ([0,1,2,3], 2, 545, 29, 29, 0.367662, 0, 0, [21,21,21,21]),
}


class MixedLayout(unittest.TestCase):
    def test_digest_and_replay_pairs(self):
        summary = study["report"]()
        self.assertEqual(summary["across"], {"repeat":[28,25,24,7],"a0":[28,25,24,7],"a1":[28,25,24,7],"a2":[28,25,25,7],"a3":[28,25,24,7],"old":[28,25,24,7],"hold":[28,28,28,28],"hold-a3":[28,28,28,28]})
        self.assertEqual(summary["rows"].keys(), EXPECTED.keys())
        for mode, row in summary["rows"].items():
            expected = EXPECTED[mode]
            with self.subTest(mode=mode):
                self.assertEqual(tuple(row[key] for key in
                                       ("slots", "physical", "cached", "previous", "token", "gap",
                                        "saves", "restores", "matched")), expected)

    def test_require_exactly_one_changed_history(self):
        ref = read("rc6-admit4")
        trial = read("rc6-layout-a0-on")
        verify = study["validate"]
        verify(trial, ref, "a0", False)
        for name, value in [("keep_idle", True), ("change_slot", 3), ("no_queue_reuse", True),
                            ("no_batch_attention", True), ("complete", False)]:
            with self.assertRaises(ValueError):
                verify(dict(trial, **{name: value}), ref, "a0", False)
        trial["cases"][0]["rows"][1]["input"] = "0"*64
        with self.assertRaisesRegex(ValueError, "input change"):
            verify(trial, ref, "a0", False)

    def test_slot_changes_are_not_counted_as_matches(self):
        a, b = read("rc6-admit4"), read("rc6-admit4")
        self.assertEqual(study["compare"](a, b), [28, 28, 28, 28])
        r = b["cases"][1]["rows"][0]
        r["slot"] += 1
        self.assertEqual(study["compare"](a, b), [28, 27, 27, 27])
        b["cases"][1]["step"] = "bad"
        with self.assertRaisesRegex(ValueError, "Mismatched steps"):
            study["compare"](a, b)

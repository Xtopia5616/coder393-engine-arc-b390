"""Rebuild all Suite end-to-end measurements from the allow-listed fields."""
import json
from pathlib import Path
import runpy
import unittest

ROOT = Path(__file__).resolve().parents[1]/"benchmarks/b390-parallel/rc6"
demo = runpy.run_path(str(ROOT/"suite_jobs.py"))
# Total ms, verified projects, model calls, output tokens, checkpoint resumes,
# review calls, counting differences, checked changes matching the one-slot run.
EXPECTED = {
    "rc6-daily-j1": (450135, 4, 19, 6636, 2, 7, 0, [0,1,2,3]),
    "rc6-daily-j1-r": (456663, 4, 19, 6734, 2, 7, 0, [0,1,2]),
    "rc6-single-j1": (477366, 4, 19, 6635, 2, 7, 0, [0,1,2,3]),
    "rc6-single-j1-r": (469429, 4, 19, 6753, 2, 7, 0, [0,1,2]),
    "rc6-dual-j1": (355793, 4, 14, 5124, 2, 7, 0, [0,2]),
    "rc6-dual-j1-r": (341295, 4, 14, 5128, 2, 7, 0, [0,2]),
    "rc6-base4-dual-j2": (366684, 4, 18, 5333, 2, 7, 0, [0]),
    "rc6-base4-dual-j2-r": (326810, 4, 14, 5126, 2, 7, 0, [0]),
    "rc6-dual-j2": (346307, 4, 14, 5063, 2, 7, 0, [0]),
    "rc6-dual-j2-r": (317361, 4, 14, 4921, 2, 7, 0, [0]),
    "rc6-quad-j4": (353940, 4, 18, 6031, 2, 7, 0, [0]),
    "rc6-quad-j4-r": (282922, 4, 14, 4932, 2, 7, 0, [0]),
    "rc6-base4-quad-j4": (295535, 4, 14, 5198, 2, 7, 0, [0,2]),
    "rc6-base4-quad-j4-r": (405145, 4, 24, 6775, 2, 8, 0, [0]),
}


def read(name):
    return json.loads((ROOT/(name+".json")).read_bytes())


class SuiteTests(unittest.TestCase):
    def test_verdicts_and_token_counts(self):
        reference = read("rc6-single-j1")["rows"]
        results = demo["report"]()
        self.assertEqual(set(results), set(EXPECTED))
        for tag, x in results.items():
            with self.subTest(tag=tag):
                d = read(tag)
                self.assertEqual(d["suite"], "9acfd1e7ca09598dbd14bbda627ce84e23dce8f9")
                for r in d["rows"]:
                    self.assertEqual(set(r), set(demo["FIELDS"]))
                    self.assertNotIn("id", r)
                    for check in r["checks"]:
                        self.assertEqual(set(check), {"stage", "ok", "results"})
                same = [i for i, (a, b) in enumerate(zip(reference, d["rows"], strict=True))
                        if a["revision"] == b["revision"]]
                reviews = sum(row["roles"].count("reviewer") for row in d["rows"])
                self.assertEqual((x["wall_ms"], x["ok"], x["calls"], x["output"], x["resumed"], reviews,
                                  x["countMismatches"], same), EXPECTED[tag])

    def test_reject_false_pass_or_missing_demo(self):
        tag = next(t for t, row in EXPECTED.items() if row[1] == 4)
        d = read(tag)
        d["rows"][0]["checks"][-1]["results"][0] = 1
        with self.assertRaisesRegex(ValueError, "Missing successful checks"):
            demo["verify"](d)
        d = read(tag)
        d["rows"][-1]["verdicts"] = 2
        with self.assertRaisesRegex(ValueError, "Missing stage verdict"):
            demo["verify"](d)
        d = read(tag)
        d["rows"][0]["checks"].insert(0, dict(ok=False, stage=0, results=[0]))
        with self.assertRaisesRegex(ValueError, "failing exit code"):
            demo["verify"](d)
        d = read(tag)
        d["rows"].pop()
        with self.assertRaises(ValueError):
            demo["verify"](d)

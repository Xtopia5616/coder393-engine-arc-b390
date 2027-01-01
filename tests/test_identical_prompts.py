"""Recompute identical-input reuse and keep edits out of the replay count."""
import json
from pathlib import Path
import runpy
import unittest

ROOT = Path(__file__).resolve().parents[1]/"benchmarks/b390-parallel"
test = runpy.run_path(str(ROOT/"turns/identical.py"))


def read(tag):
    sub = "rc6" if tag.startswith("rc6-") else "turns"
    return json.loads((ROOT/sub/(tag+".json")).read_bytes())


EXPECTED = {
    "l-2-512": ([[18,18,0],[5,5,13]], [2202.558,2128.405,6,16,16,16,16,16], [10076.145,9975.567,3,6,6,6,6,0]),
    "l-4-512": ([[54,54,0],[11,11,43]], [2732.8,2457.032,8,32,32,32,24,8], [15049.45,14185.481,2,12,6,12,9,0]),
    "l-4-4096": ([[54,54,0],[11,11,43]], [4154.85,3054.413,8,32,32,18,21,0], [17179.026,18643.921,1,12,7,6,8,0]),
    "l-2-4096": ([[18,18,0],[5,5,13]], [2882.315,2609.24,7,16,16,15,16,0], [10612.168,10249.248,2,6,6,6,6,0]),
    "l-2-16384": ([[18,18,0],[5,5,13]], [3150.66,2778.711,8,16,16,1,16,0], [11325.875,10902.791,3,6,6,0,6,0]),
    "l-4-8192": ([[54,54,0],[11,11,43]], [4274.965,3213.423,8,32,32,32,32,0], [16217.902,15616.271,3,12,6,12,12,0]),
    "rc6-identical-2-512": ([[18,18,0],[5,5,13]], [1747.191,1640.004,5,16,16,16,16,16], [9212.983,8784.016,3,6,6,6,6,0]),
    "rc6-identical-4-4096": ([[54,54,0],[54,54,0]], [3524.797,3462.469,6,32,32,32,32,32], [16168.271,15885.23,3,12,12,12,12,0]),
    "rc6-identical-2-4096": ([[18,18,0],[5,5,13]], [2373.759,2026.496,8,16,16,15,16,0], [9347.939,8498.424,3,6,6,6,6,0]),
    "rc6-identical-2-16384": ([[18,18,0],[5,5,13]], [2622.063,2292.869,8,16,16,1,16,0], [8664.837,8553.798,3,6,6,0,6,0]),
}
PEERS = {
    "l-2-512-p0": ([8,8,8,8,8], [3,3,3,3,0]),
    "l-2-512-p1": ([8,8,8,8,8], [3,3,3,3,0]),
    "l-4-512-p0": ([24,24,24,24,24], [9,9,9,8,0]),
    "l-4-512-p3": ([24,24,24,24,24], [9,9,9,9,0]),
    "l-4-4096-p0": ([24,24,24,24,24], [9,9,9,7,0]),
    "l-4-4096-p3": ([24,24,24,24,24], [9,7,9,6,0]),
    "l-2-4096-p0": ([8,8,8,8,8], [3,3,3,3,0]),
    "l-2-4096-p1": ([8,8,8,8,8], [3,3,3,3,0]),
}


class FullRepeats(unittest.TestCase):
    def test_repeated_prompt_and_edits(self):
        for name, (totals, small, large) in EXPECTED.items():
            with self.subTest(name=name):
                off, on = (read(name+"-"+k) for k in ("off", "on"))
                verify = test["compare"](off, on)
                self.assertEqual([[r["saves"], r["restores"], len(r["hits"])] for r in (off, on)], totals)
                self.assertEqual((verify["same"], verify["long"]), (small, large))
                for d in (off, on):
                    first = {r["task"] for r in d["cases"][0]["rows"]}
                    self.assertFalse(first.intersection(t for _, t in d["hits"]))

    def test_changing_one_neighbour(self):
        for name, expected in PEERS.items():
            with self.subTest(name=name):
                ref = read(name.rsplit("-", 1)[0]+"-on")
                result = test["compare"](ref, read(name))
                self.assertEqual((result["same"][3:], result["long"][3:]), expected)

    def test_reject_four_slot_replay_in_release(self):
        d = read("l-4-512-on")
        d["runtime"] = "1.1.0-rc.6"
        with self.assertRaisesRegex(ValueError, "Unexpected replay count"):
            test["verify"](d)

    def test_reject_replay_on_an_edit(self):
        data = read("l-2-512-on")
        r = next(b for b in data["cases"] if b["step"] == "edit")["rows"][-1]
        data["hits"].append([r["slot"], r["task"]])
        with self.assertRaisesRegex(ValueError, "Not an exact repeat"):
            test["verify"](data)
        data["hits"].pop()
        r["cached"] = r["cached"]+r["prompt"]-1
        r["prompt"] = 1
        with self.assertRaisesRegex(ValueError, "Reused a changed position"):
            test["verify"](data)

    def test_repeated_top_scores(self):
        for tag, n, same_ids, exact, changed, peak in (
            ("rc6-identical-2-512", 16, 16, 16, 0, 0.000000),
            ("rc6-identical-4-4096", 32, 32, 32, 0, 0.000000),
            ("rc6-identical-2-4096", 16, 7, 0, 0, 0.107662),
            ("rc6-identical-2-16384", 16, 0, 0, 0, 0.133969),
        ):
            with self.subTest(tag=tag):
                a, b = (read(tag+"-"+k) for k in ("off", "on"))
                test["compare"](a, b)
                pairs = [(x["top"], y["top"])
                         for left, right in zip(a["cases"], b["cases"], strict=True)
                         if left["step"] == "same"
                         for x, y in zip(left["rows"], right["rows"], strict=True)]
                self.assertEqual(len(pairs), n)
                self.assertEqual(sum(x == y for x, y in pairs), exact)
                self.assertEqual(sum([i for i, _ in x] == [j for j, _ in y] for x, y in pairs), same_ids)
                self.assertEqual(sum(x[0][0] != y[0][0] for x, y in pairs), changed)
                self.assertEqual(round(max(abs(x[0][1] - y[0][1]) for x, y in pairs), 6), peak)

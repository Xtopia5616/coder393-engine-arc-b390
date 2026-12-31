"""Check the scheduling trace and output at every step of the 4 x 24K diagnostic."""
import json
from pathlib import Path
import runpy
import unittest

DATA = Path(__file__).resolve().parents[1] / "benchmarks/b390-parallel/gemm"
probe = runpy.run_path(str(DATA / "compare_logits.py"))
resident = probe["resident"]


def read(name):
    return json.loads((DATA / (name + ".json")).read_bytes())


class Diagnosis(unittest.TestCase):
    def test_rounds_and_predictions(self):
        baseline = read("z-reply4-24-0")
        for name, expected in (
            ("z-ranks4-24-0", [[[64,64,64,43],6,7,7,0,0,[2801842,2511309]],[[64,64,64,64],None,None,None,256,256,[3070920,2723129]],[[64,64,64,64],None,None,None,256,256,[3079113,2735064]],[[64,64,64,64],None,None,None,256,256,[3017360,2771906]]]),
            ("zc-ranks4-24-1", [[[64,64,64,62],6,16,16,0,0,[2693323,2418130]],[[64,64,64,64],None,None,None,256,256,[2916958,2637812]],[[64,64,64,64],None,None,None,256,256,[2942152,2619434]],[[64,64,64,64],None,None,None,256,256,[2895686,2633893]]]),
            ("zf-ranks4-24-0", [[[64,64,64,64],None,None,None,0,0,[None,None]],[[64,64,64,64],None,None,None,256,256,[None,None]],[[64,64,64,64],None,None,None,256,256,[None,None]],[[64,64,64,64],None,None,None,256,256,[None,None]]]),
        ):
            with self.subTest(name=name):
                d = read(name)
                self.assertEqual(d["files"], baseline["files"])
                self.assertTrue(d["complete"])
                self.assertGreaterEqual(d["min_free_mib"], 256)
                self.assertEqual((d["slots"], d["length"], d["ctx"]), (4, 24576, 32768))
                self.assertEqual(d["cap"], {"z": 0, "zc": 6, "zf": 4}[name.split("-")[0]])
                cases = d["cases"]
                self.assertEqual(len(cases), 10)
                self.assertEqual(len(d["pairs"]), 4)
                for i, c in enumerate(cases):
                    self.assertEqual(c["selected"], probe["pair"].route(i-2, 0, d["reverse"]))
                    self.assertEqual(len(c["rows"]), 4)
                    self.assertEqual(len(c["rounds"]), 4)
                    self.assertEqual(len(c["ranks"]), 4 if i >= 4 else 0)
                    self.assertEqual([r["slot"] for r in c["rows"]], list(range(4)))
                    if i >= 2:
                        self.assertEqual(len(c["hits"]), 1)
                    for j, r in enumerate(c["rows"]):
                        self.assertEqual(r["input"], baseline["cases"][i]["rows"][j]["input"])
                        self.assertEqual(r["cached"] + r["prompt"], d["length"]+11*j)
                        self.assertEqual(len(r["ids"]), 64)
                        self.assertEqual(resident.fingerprint(r["ids"]), r["output"])
                        events = c["rounds"][j]
                        self.assertGreater(len(events), 0)
                        self.assertTrue(all(len(e) == 7 for e in events))
                        for x, y in zip(events, events[1:]):
                            self.assertEqual(x[0]+x[3], y[0])
                    if i >= 3 and i%2:
                        u, v = cases[i-1:i+1]
                        old, new = (v, u) if u["selected"] else (u, v)
                        self.assertEqual(probe["compare"](old, new), d["pairs"][(i-3)//2])
                        if d["cap"] == 0 and i == 3:
                            for a in (old, new):
                                ref = next(t for t in baseline["cases"][2:] if t["selected"] == a["selected"])
                                self.assertEqual([r["output"] for r in ref["rows"]], [r["output"] for r in a["rows"]])
                info = probe["overview"](d)
                actual = [[t["shared"], t["decision"], t["width"], t["work"], t["scores"], t["exact"],
                           [x["us"] if x else None for x in t["first"]]] for t in info]
                self.assertEqual(actual, expected)
                for row in info:
                    for window in row["first"]:
                        if window:
                            self.assertEqual(window["next"], 4 if window["poor"] or window["slow"] else 6)

    def test_against_policy_threshold(self):
        self.assertIsNone(probe["first_window"]([]))
        d = probe["overview"](read("z-ranks4-24-0"))[0]
        self.assertEqual(d["shared"], [64, 64, 64, 43])
        self.assertEqual((d["decision"], d["width"]), (6, 7))
        self.assertEqual([(v["tokens"], v["unit_ms"], v["threshold_ms"], v["next"]) for v in d["first"]],
                         [(15, 186.789, 172.2, 4), (15, 167.421, 172.2, 6)])

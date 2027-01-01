"""Verify positive and negative sampler controls in the candidate and release builds."""
import json
from pathlib import Path
import runpy
import unittest

from scripts import draft_edges

ROOT = Path(__file__).resolve().parents[1] / "benchmarks" / "b390-parallel"


def read(tag, sub="turns"):
    return json.loads((ROOT/sub/(tag+".json")).read_bytes())


class FinalDraft(unittest.TestCase):
    def test_sampler_construction(self):
        q = draft_edges.resident.request(0, [12, 13], 16)
        draft_edges.apply_sampler(q, "grammar", 222)
        self.assertFalse(q["ignore_eos"])
        self.assertEqual(q["grammar"], "root ::= " + " ".join(["<[222]>"] * 16))
        self.assertNotIn("logit_bias", q)
        for mode, name, value in (("bias", "logit_bias", [[23, 250.0]]),
                                  ("rank", "n_probs", 4), ("sample", "temperature", 0.6)):
            q = draft_edges.resident.request(1, [10, 11], 16)
            draft_edges.apply_sampler(q, mode, 23)
            self.assertEqual(q[name], value)
            self.assertTrue(q["ignore_eos"])
            self.assertNotIn("grammar", q)

    def test_budget_controls(self):
        for n in (2, 4):
            for group, baseline, enabled, limit in (
                ("turns", f"u{n}-bounds-0", f"u{n}-bounds-3", 3),
                ("rc6", f"rc6-compare-bounds-{n}", f"rc6-bounds-{n}", 3),
            ):
                with self.subTest(n=n, group=group):
                    a, b = read(baseline, group), read(enabled, group)
                    self.assertEqual(a["files"], b["files"])
                    self.assertEqual(a["slots"], n)
                    self.assertEqual(b["slots"], n)
                    self.assertEqual((a["threshold"], b["threshold"]), (0, limit))
                    self.assertEqual(a["ids"], b["ids"])
                    verify = (draft_edges.verify if group == "rc6" else
                              runpy.run_path(str(ROOT/"turns/draft_edges.py"))["verify"])
                    for trial in (a, b):
                        events = verify(trial)
                        self.assertEqual(events, trial["counts"])
                        for step, count in events.items():
                            if step not in ("greedy", "mixed"):
                                self.assertEqual(count, 0)
                    self.assertEqual(a["tails"], [])
                    self.assertGreater(b["counts"]["greedy"], 0)
                    for x, y in zip(a["cases"], b["cases"], strict=True):
                        self.assertEqual([r["input"] for r in x["rows"]], [r["input"] for r in y["rows"]])

    def test_reject_grammar_padding(self):
        d = read("rc6-bounds-4", "rc6")
        task = next(b for b in d["cases"] if b["step"] == "grammar")["rows"][1]["task"]
        d["tails"].append([1, task, 6, 3, 4])
        with self.assertRaisesRegex(ValueError, "Unexpected draft"):
            draft_edges.verify(d)

    def test_reject_duplicated_tail(self):
        d = read("rc6-bounds-2", "rc6")
        d["tails"].append(d["tails"][-1])
        with self.assertRaisesRegex(ValueError, "remaining budget"):
            draft_edges.verify(d)

    def test_long_and_short_output_limits(self):
        caps = runpy.run_path(str(ROOT / "rc6/draft_limits.py"))
        for key, expected in (
            ("budgets-2-short", [[23.751,21.701,18,22,44,44],[14.769,12.918,11,12,24,24],[8.982,8.783,7,10,20,20],196,226,16,42]),
            ("budgets-2-long", [[22.063,20.985,7,8,16,16],[22.063,20.985,7,8,16,16],[0,0,0,0,0,0],708,734,10,28]),
            ("budgets-4-short", [[28.424,26.125,13,22,82,88],[18.839,16.412,11,12,43,48],[9.585,9.713,2,10,39,40],381,420,26,57]),
            ("budgets-4-long", [[32.788,30.597,5,8,28,32],[32.788,30.597,5,8,28,32],[0,0,0,0,0,0],1406,1447,19,49]),
        ):
            with self.subTest(mode=key):
                a, b = (read(prefix+key, "rc6") for prefix in ("rc6-compare-", "rc6-"))
                before, after = caps["compare"](a, b)
                self.assertEqual(a["forced_ids"], b["forced_ids"])
                self.assertEqual(a["rounds"], 2)
                self.assertEqual(b["rounds"], 2)
                stats = []
                for choose in (lambda n: True, lambda n: n >= 8, lambda n: n < 8):
                    pairs = [(x, y) for x, y in zip(a["cases"], b["cases"], strict=True)
                             if x["turn"] >= 0 and choose(x["rows"][0]["n"])]
                    rows = [(r, s) for x, y in pairs for r, s in zip(x["rows"], y["rows"], strict=True)]
                    stats.append([round(sum(x["ms"] for x, _ in pairs)/1000, 3),
                                  round(sum(y["ms"] for _, y in pairs)/1000, 3),
                                  sum(x["ms"] > y["ms"] for x, y in pairs), len(pairs),
                                  sum(x["output"] == y["output"] for x, y in rows), len(rows)])
                stats.extend([before["accepted"], after["accepted"], after["tails"], after["clipped"]])
                self.assertEqual(stats, expected)

    def test_invalid_early_tail(self):
        caps = runpy.run_path(str(ROOT / "rc6/draft_limits.py"))
        d = read("rc6-budgets-2-short", "rc6")
        line = next(tasks for tasks, b in zip(d["tasks"], d["cases"], strict=True) if b["rows"][0]["n"] == 7)
        d["tails"].append([0, line[0], 6, 3, 4])
        with self.assertRaisesRegex(ValueError, "first accepted"):
            caps["verify"](d)

    def test_array_task_and_slot_accounting(self):
        caps = runpy.run_path(str(ROOT / "rc6/draft_limits.py"))
        for key, expected in (
            ("budgets-2-short", {"rows":[44,0,0,0,0,0],"same":[22,18,23.751,21.701],"same_slots":[22,18,23.751,21.701]}),
            ("budgets-2-long", {"rows":[16,0,0,0,0,0],"same":[8,7,22.063,20.985],"same_slots":[8,7,22.063,20.985]}),
            ("budgets-4-short", {"rows":[88,40,27,34,5,1],"same":[16,8,19.505,18.291],"same_slots":[8,3,8.796,8.484]}),
            ("budgets-4-long", {"rows":[32,18,19,16,4,0],"same":[4,3,17.423,16.482],"same_slots":[1,1,3.464,3.046]}),
        ):
            with self.subTest(key=key):
                a, b = (read(prefix+key, "rc6") for prefix in ("rc6-compare-", "rc6-"))
                self.assertEqual(caps["placement"](a, b), expected)
        data = read("rc6-budgets-4-short", "rc6")
        i = next(i for i, case in enumerate(data["cases"])
                 if any(row["slot"] != k for k, row in enumerate(case["rows"])))
        data["tasks"][i].sort()
        with self.assertRaisesRegex(ValueError, "array index"):
            caps["verify"](data)

"""Verify the HTTP work mix with equal task order and no omitted failures."""
import json
from pathlib import Path
import runpy
import unittest

ROOT = Path(__file__).resolve().parents[1] / "benchmarks/b390-parallel/rc6"
tasks = runpy.run_path(str(ROOT / "compare_tasks.py"))


class TaskSet(unittest.TestCase):
    def test_observed_http_results(self):
        reports = {k: tasks["report"](k) for k in ("tasks", "solo")}
        checked = set()
        for workload, name, expected in (
            ("tasks", "daily-suite1", (76.5436, 137, 144, 14736, 22311, 12184.51, 6, 2)),
            ("tasks", "suite1", (74.3208, 138, 144, 14624, 29640, 12786.03, 6, 2)),
            ("tasks", "base4-suite2", (57.4934, 126, 144, 13961, 14710, 6554.58, 14, 7)),
            ("tasks", "base5-suite2", (56.9192, 122, 144, 13919, 13712, 6446.97, 15, 5)),
            ("tasks", "suite2", (57.2331, 121, 144, 14232, 13206, 5967.97, 14, 7)),
            ("tasks", "suite4", (56.1949, 126, 144, 13981, 13220, 4932.4, 11, 9)),
            ("tasks", "base5-suite4", (61.0384, 131, 144, 14662, 14773, 5241.83, 6, 5)),
            ("tasks", "base4-suite4", (64.4699, 127, 144, 13994, 13227, 5872.16, 11, 7)),
            ("solo", "daily-chats", (13.1876, 12, 18, 2144, 36756, 16163.51, 0, 0)),
            ("solo", "idlectx-s1-1", (13.2178, 12, 18, 2144, 36756, 15887.71, 0, 0)),
            ("solo", "idlectx-1", (13.4247, 12, 18, 2350, 36754, 17458.17, 0, 0)),
        ):
            with self.subTest(workload=workload, name=name):
                r = reports[workload][name]
                self.assertEqual((r["median_s"], r["passed"], r["n"], r["generated"], r["read"],
                                  r["first_p95_ms"], r["missing_first"], len(r["warmup_failures"])), expected)
                for key in ("n", "passed", "read", "generated", "missing_first"):
                    self.assertEqual(r[key], sum(g[key] for g in r["groups"].values()))
                self.assertEqual(sum(r["failures"].values()), r["n"] - r["passed"])
                checked.add(name)
        self.assertEqual(checked, {name for names, _, _ in tasks["SUITES"].values() for name in names})

    def test_reject_data_drift(self):
        _, groups, warmup = tasks["SUITES"]["tasks"]
        for key in ("request", "summary", "runtime", "schedule", "drop", "version"):
            with self.subTest(mutation=key):
                a, b = tasks["load"]("suite2")
                if key == "request":
                    b["batches"][0]["rows"][0]["request"] = "a"*64
                elif key == "summary":
                    b["batches"][0]["wall_s"] += 1
                elif key == "runtime":
                    b["files"]["ggml-vulkan.dll"] = "e"*64
                elif key == "schedule":
                    b["batches"].reverse()
                elif key == "drop":
                    b["batches"] = b["batches"][1:]
                else:
                    b["runtime"] = "1.1.0-rc.5"
                with self.assertRaises(ValueError):
                    tasks["validate"]("suite2", [a, b], groups, warmup, {}, {})

    def test_invoice_explanation_preserves_original_scores(self):
        reports = {k: tasks["report"](k) for k in ("tasks", "solo")}
        for mode, name, main, warmup in (
            ("tasks", "daily-suite1", {"empty_newline":6,"other":1}, {"empty_newline":2}),
            ("tasks", "suite1", {"empty_newline":6}, {"empty_newline":2}),
            ("tasks", "base4-suite2", {"constant_branch":2,"double_subtotal":1,"empty_newline":14,"missing_take":1}, {"double_guard":1,"empty_newline":6}),
            ("tasks", "base5-suite2", {"double_amount":1,"empty_eos":3,"empty_newline":12,"merged_and_double":1,"redundant_balance":2,"undefined_subtotal":3}, {"empty_eos":1,"empty_newline":3,"incomplete_code":1}),
            ("tasks", "suite2", {"constant_branch":3,"double_amount":3,"empty_eos":5,"empty_newline":9,"pass_by_value":1,"unrequested_change":1,"wrong_guard":1}, {"constant_branch":1,"empty_eos":2,"empty_newline":4}),
            ("tasks", "suite4", {"empty_newline":11,"three_codes":6,"unrequested_change":1}, {"all_checks":1,"empty_newline":4,"other":2,"three_codes":2}),
            ("tasks", "base5-suite4", {"double_subtotal":1,"empty_newline":6,"repeated_codes":1,"three_codes":5}, {"empty_newline":3,"three_codes":2}),
            ("tasks", "base4-suite4", {"all_checks":1,"double_amount":2,"double_constant":1,"empty_newline":11,"missing_return":1,"missing_return_and_ref":1}, {"double_subtotal":1,"empty_newline":4,"missing_return_bad_map":1,"other":1}),
            ("solo", "daily-chats", {"separate":6}, {}),
            ("solo", "idlectx-s1-1", {"separate":6}, {}),
            ("solo", "idlectx-1", {"combined":6}, {}),
        ):
            with self.subTest(mode=mode, name=name):
                record = reports[mode][name]
                self.assertEqual(record["failed_forms"], main)
                self.assertEqual(record["warmup_forms"], warmup)
                self.assertEqual(sum(main.values()), record["n"] - record["passed"])
                self.assertEqual(sum(warmup.values()), len(record["warmup_failures"]))
        for q in (-1000, -1, 0, 1, 1000):
            for p in (-1000, -1, 0, 1, 1000):
                self.assertEqual(q <= 0 or p <= 0, not q > 0 or not p > 0)
                self.assertEqual(q <= 0 or p <= 0, not (q > 0 and p > 0))

    def test_invoice_text_must_match_the_entire_known_answer(self):
        for digest, label in tasks["invoice_variants"]().items():
            row = dict(ok=False, name="chat-cache-invoice", stop="stop", output=digest)
            explain = tasks["explain_failures"]
            self.assertEqual(explain([row]), {label: 1})
            self.assertEqual(explain([dict(row, ok=True)]), {})
            for update in (dict(name="lock"), dict(stop="length"), dict(output="b" * 64)):
                self.assertEqual(explain([dict(row, **update)]), {"other": 1})

    def test_multi_chat_guards_match_exactly_including_warmup(self):
        explain = tasks["explain_failures"]
        failures = 0
        for tag, main, warmup in (
            ("off6-desk4-512", {"combined":1}, {"combined":1}),
            ("rc6-desk4-512", {"combined":1}, {"separate":1}),
            ("off6-desk4-1024", {"combined":2}, {"separate":1}),
            ("rc6-desk4-1024", {"combined":3}, {"separate":1}),
            ("off6-long4-1024", {"combined":4}, {"separate":1}),
            ("rc6-long4-1024", {"combined":2,"separate":1}, {"combined":2}),
        ):
            with self.subTest(tag=tag):
                data = json.loads((ROOT/(tag+".json")).read_bytes())
                for scored, expected in ((True, main), (False, warmup)):
                    rows = [row for batch in data["batches"] if (batch["repeat"] >= 0) == scored
                            for row in batch["rows"]]
                    self.assertEqual(explain(rows), expected)
                    self.assertEqual(sum(expected.values()), sum(row.get("ok") is False for row in rows))
                    if scored:
                        failures += sum(expected.values())
        self.assertEqual(failures, 14)

    def test_two_eligible_food_lines_can_expose_different_extra_additions(self):
        # Handwritten arithmetic on the two known mutants. No generated
        # code is imported or executed. A non-member pays 499 for shipping.
        def total(label):
            subtotal = 0
            for amount in (100, 200):
                if label == "double_subtotal":
                    subtotal += subtotal
                elif label == "double_amount":
                    subtotal += subtotal and amount or amount
                elif label == "double_constant":
                    subtotal += subtotal if False else amount
                subtotal += amount
            return subtotal + 499

        forms = set(tasks["invoice_variants"]().values())
        self.assertTrue({"double_subtotal", "double_amount", "redundant_balance", "incomplete_code"} <= forms)
        self.assertEqual(total("reference"), 799)
        self.assertEqual(total("double_subtotal"), 899)
        self.assertEqual(total("double_amount"), 1099)
        self.assertEqual(total("double_constant"), 1099)

    def test_grouped_grades_keep_all_requests_including_empty_answers(self):
        expected = {
            "daily-suite1": [24,23,12,6,12,60],
            "suite1": [24,24,12,6,12,60],
            "base4-suite2": [24,20,11,2,9,60],
            "base5-suite2": [24,17,11,1,9,60],
            "suite2": [24,16,12,2,7,60],
            "suite4": [24,24,12,0,6,60],
            "base5-suite4": [24,23,12,6,6,60],
            "base4-suite4": [23,19,12,1,12,60],
        }
        for name, values in expected.items():
            with self.subTest(name=name):
                rows = [row for turn in tasks["measured"](tasks["load"](name)) for batch in turn for row in batch["rows"]]
                turns = [batch for turn in tasks["measured"](tasks["load"](name)) for batch in turn]
                groups = [[] for _ in values]
                for b in turns:
                    for r in b["rows"]:
                        is_code = r["name"].removeprefix("work-") in ("invoice", "lock")
                        k = b["group"]
                        if k in ("code", "four", "work2", "work4"):
                            column = 2 * (not is_code) + int(k in ("work2", "work4"))
                        else:
                            column = 4 if k == "follow" else 5
                        groups[column].append(r["ok"])
                self.assertEqual(list(map(len, groups)), [24, 24, 12, 12, 12, 60])
                self.assertEqual(list(map(sum, groups)), values)
                self.assertEqual(sum(values), sum(r["ok"] for r in rows))

    def test_input_digests_reproduce_the_actual_http_body_including_prompt_cache(self):
        for suite, name in (("solo", "daily-chats"), ("tasks", "suite2")):
            _, groups, warmup = tasks["SUITES"][suite]
            pair = tasks["load"](name)
            # A consistent but wrong digest across both launches and every
            # repeat cannot stand in for the fixed request.
            target = pair[0]["batches"][0]["rows"][0]["name"]
            for trial in pair:
                for b in trial["batches"]:
                    for row in b["rows"]:
                        if row["name"] == target:
                            row["request"] = "9"*64
            with self.assertRaisesRegex(ValueError, "Changed prompt"):
                tasks["validate"](name, pair, groups, warmup, {}, {})

    def test_correct_whole_batches_with_equal_outputs_and_lengths(self):
        expected = {
            "daily-suite1/suite1": (48, 108, 7, 5, 38, 17496, 20506, 324.6921, 311.3942),
            "daily-suite1/suite2": (39, 90, 15, 6, 27, 17298, 12940, 281.3178, 214.2704),
            "suite1/suite2": (40, 92, 14, 6, 27, 15904, 12951, 274.7517, 223.5182),
            "base4-suite2/suite2": (37, 84, 17, 6, 20, 12442, 11955, 190.2892, 185.3986),
            "base5-suite2/suite2": (36, 82, 18, 6, 17, 11935, 11940, 187.2095, 188.7382),
            "daily-suite1/suite4": (41, 94, 13, 6, 32, 17308, 12945, 310.6546, 228.6782),
            "suite1/suite4": (41, 94, 12, 7, 29, 20318, 12945, 298.2467, 228.6782),
            "base4-suite4/suite4": (37, 84, 15, 8, 27, 11942, 11942, 204.1077, 184.2844),
            "base5-suite4/suite4": (42, 96, 13, 5, 35, 13439, 12947, 248.2854, 234.609),
        }
        compared = tasks["matched"]()
        self.assertEqual(set(compared), set(expected))
        for name, data in compared.items():
            with self.subTest(name=name):
                actual = tuple(data[k] for k in ("kept", "requests", "failed", "different", "faster"))
                self.assertEqual(actual + tuple(data["prompt"] + data["seconds"]), expected[name])
                self.assertEqual(data["kept"] + data["failed"] + data["different"], 60)
                for side in range(2):
                    self.assertEqual(data["prompt"][side], sum(v[side] for v in data["prompt_by_group"].values()))
                    self.assertAlmostEqual(data["seconds"][side], sum(p[side] for p in data["by_order"]), delta=.00011)

    def test_one_bad_lane_excludes_a_whole_batch_even_if_the_other_is_identical(self):
        before = dict(name="x", request="p", ok=True, output="abc", n=1, prompt=10)
        second = dict(before, name="y", request="q")

        def trial(row):
            return [{"batches": [dict(group="code", repeat=0, rows=[before, row], wall_s=2)]}]

        compare = tasks["exact_batches"]
        ref = trial(second)
        self.assertEqual(compare(ref, ref)["requests"], 2)
        for field, value in (("output", "def"), ("n", 2), ("ok", False)):
            data = compare(ref, trial(dict(second, **{field: value})))
            self.assertEqual((data["kept"], data["requests"], data["seconds"]), (0, 0, [0, 0]))
            self.assertEqual(data["failed" if field == "ok" else "different"], 1)
        with self.assertRaisesRegex(ValueError, "Unmatched inputs"):
            compare(ref, trial(dict(second, request="new")))

    def test_newline_requires_an_empty_answer_and_a_single_token(self):
        row = dict(name="market", ok=False, output=tasks["digest"](b""), stop="word",
                   stop_marker="newline", n=1, first_ms=None)
        explain = tasks["explain_failures"]
        self.assertEqual(explain([row]), {"empty_newline": 1})
        self.assertEqual(explain([dict(row, stop="eos", stop_marker=None)]), {"empty_eos": 1})
        for other in (dict(output="a" * 64), dict(n=2), dict(stop="eos"), dict(first_ms=0)):
            self.assertEqual(explain([dict(row, **other)]), {"other": 1})

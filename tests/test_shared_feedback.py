"""Replay width-policy decisions and recompute the guarded service measurements."""
import json
from pathlib import Path
import runpy
import unittest

DATA = Path(__file__).resolve().parents[1] / "benchmarks/b390-parallel"
probe = runpy.run_path(str(DATA/"turns/feedback.py"))


class SharedFeedback(unittest.TestCase):
    def test_window_admission(self):
        one = [24576, 6, 6, 2, 366000, 164000, 6, 4, 1]
        window = probe["first_window"]
        sample = [one] * 6
        self.assertTrue(window(sample)["slow"])
        self.assertFalse(window(sample)["poor"])
        self.assertIsNone(window(sample[:5]))
        self.assertIsNone(window([one[:2] + [15] + one[3:]] + sample[:5]))
        self.assertIsNone(window([[24576, 4, 4] + one[3:]] + sample[:5]))

    def test_per_slot_selection(self):
        builds = {}
        for stem, expected in (
            ("g-feedback-2-32-code-a", (2982.5, 3010.56, 0, 0, 0, 0, 8, 0, 8, -0.68, 3236.88, 3260.7, 0, 0, 0, 0, 8, 8, 8, -0.97)),
            ("g-feedback-2-4-mix-a", (8756.53, 8767.09, 4, 4, 0, 0, 8, 0, 8, -0.37, 8971.65, 8976.93, 4, 4, 0, 0, 8, 8, 8, -0.19)),
            ("g-feedback-4-16-code-a", (4785.47, 4786.58, 0, 0, 0, 0, 16, 0, 16, -0.43, 5331.45, 5289.34, 0, 0, 0, 0, 16, 16, 16, 1.07)),
            ("g-feedback-4-24-code-a", (5730.91, 5731.27, 0, 0, 0, 0, 16, 0, 16, -0.05, 6175.22, 6124.3, 0, 0, 0, 0, 16, 16, 16, 0.57)),
            ("g-feedback-4-24-code-b", (5754.33, 5842.87, 0, 0, 0, 0, 16, 0, 16, -1.75, 6209.04, 6288.94, 1, 0, 1, 0, 15, 12, 13, -1.33)),
            ("g-feedback-4-24-mix-a", (11620.12, 11762.65, 8, 8, 0, 0, 16, 0, 16, -1.11, 12123.88, 12296.53, 8, 8, 0, 0, 16, 16, 16, -1.4)),
            ("g-feedback-4-4-mix-a", (13284.55, 13042.4, 8, 8, 0, 0, 16, 0, 16, 1.87, 13777.82, 13484.93, 8, 8, 0, 0, 16, 16, 16, 2.08)),
            ("rc6-feedback-4-24-code-f", (5262.55, 5267.39, 0, 0, 0, 0, 16, 0, 16, -0.1, 5623.23, 5635.78, 0, 0, 0, 0, 16, 16, 16, 0.17)),
            ("rc6-feedback-4-24-mix-f", (11774.86, 11864.05, 8, 8, 0, 0, 16, 0, 16, -1.02, 12266.18, 12389.89, 8, 8, 0, 0, 16, 16, 16, -0.94)),
        ):
            with self.subTest(stem=stem):
                final = stem.startswith("rc6-")
                folder = DATA/("rc6" if final else "turns")
                old, new = [json.loads((folder/(stem+"-"+k+".json")).read_bytes()) for k in ("off", "on")]
                for d in (old, new):
                    self.assertTrue(d["complete"])
                    version = "1.1.0-rc.6" if final else "1.1.0-rc.5-feedback-g"
                    self.assertEqual(d["runtime"], version)
                    self.assertEqual(d["files"], builds.setdefault(version, d["files"]))
                    self.assertEqual(d["slots"], int(stem.split("-")[2]))
                    self.assertEqual(d["length"], 1024 * int(stem.split("-")[3]))
                    self.assertEqual(d["mixed"], "-mix-" in stem)
                    self.assertEqual(probe["summarize"](d), d["summary"])
                    for block in d["summary"].values():
                        self.assertEqual(block["drops"], block["poor"] + block["speed_drop"])
                        self.assertEqual(block["speed_drop"], block["slow_only"] if d["off"] else 0)
                    for i, row in enumerate(d["observations"]):
                        self.assertEqual(len(row["ranks"]), d["slots"] if i in (3, 4, 7, 8) else 0)
                        for events in row["rounds"]:
                            self.assertTrue(events)
                            for u, v in zip(events, events[1:]):
                                self.assertEqual(u[0]+u[3], v[0])
                stats = probe["compare"](old, new)
                observed = []
                for key in ("plain", "scored"):
                    a, b, comp = stats["old"][key], stats["new"][key], stats[key]
                    self.assertEqual(comp["rows"], 4 * old["slots"])
                    observed.extend([a["ms"], b["ms"], a["drops"], b["drops"], a["speed_drop"],
                                     b["speed_drop"], comp["same"], comp["ranks"], comp["drafts"], comp["saving"]])
                self.assertEqual(tuple(observed), expected)

    def test_fourth_lane_at_the_private_timing_cutoff(self):
        outcomes = set()
        for sequence, expected in (
            ("b-off", [(170.637, 6), (171.106, 6), (170.847, 6), (173.010, 4)]),
            ("b-on", [(172.874, 6), (173.067, 6), (171.438, 6), (173.544, 6)]),
        ):
            d = json.loads((DATA/"turns"/f"g-feedback-4-24-code-{sequence}.json").read_bytes())
            observed = []
            for pos in (3, 4, 7, 8):
                row = d["observations"][pos]
                six = row["rounds"][3][:6]
                self.assertEqual([x[3] for x in six], [2, 4, 3, 1, 3, 2])
                self.assertTrue(all(x[5] == 164000 and x[7] == 4 for x in six))
                unit = sum(x[4] for x in six) / 15000
                observed.append((round(unit, 3), six[-1][6]))
                outcomes.add((six[-1][6], row["rows"][3]["output"]))
            self.assertEqual(observed, expected)
        self.assertEqual({pair[0] for pair in outcomes}, {4, 6})
        self.assertEqual(len(outcomes), 2)
        self.assertEqual(len({pair[1] for pair in outcomes}), 2)


trace = runpy.run_path(str(DATA/"rc6/feedback_windows.py"))


class CountedFeedback(unittest.TestCase):
    def test_first_decision_including_intervening_copies(self):
        expected = {
            "rc6-feedback-4-24-code-f-off": (32, 0, 24, 8, 24, 0, 0, 0),
            "rc6-feedback-4-24-code-f-on": (32, 0, 24, 8, 24, 0, 0, 0),
            "rc6-feedback-4-24-mix-f-off": (32, 24, 0, 8, 24, 16, 0, 16),
            "rc6-feedback-4-24-mix-f-on": (32, 24, 0, 8, 24, 16, 0, 16),
            "g-feedback-2-32-code-a-off": (16, 0, 16, 0, 16, 0, 0, 0),
            "g-feedback-2-32-code-a-on": (16, 0, 16, 0, 16, 0, 0, 0),
            "g-feedback-2-4-mix-a-off": (16, 8, 0, 8, 8, 8, 0, 8),
            "g-feedback-2-4-mix-a-on": (16, 8, 0, 8, 8, 8, 0, 8),
            "g-feedback-4-16-code-a-off": (32, 0, 24, 8, 24, 0, 0, 0),
            "g-feedback-4-16-code-a-on": (32, 0, 24, 8, 24, 0, 0, 0),
            "g-feedback-4-24-code-a-off": (32, 8, 16, 8, 24, 0, 0, 0),
            "g-feedback-4-24-code-a-on": (32, 8, 16, 8, 24, 0, 0, 0),
            "g-feedback-4-24-code-b-off": (32, 8, 15, 9, 23, 0, 1, 1),
            "g-feedback-4-24-code-b-on": (32, 8, 16, 8, 24, 0, 3, 0),
            "g-feedback-4-24-mix-a-off": (32, 24, 0, 8, 24, 16, 0, 16),
            "g-feedback-4-24-mix-a-on": (32, 24, 0, 8, 24, 16, 0, 16),
            "g-feedback-4-4-mix-a-off": (32, 24, 0, 8, 24, 16, 0, 16),
            "g-feedback-4-4-mix-a-on": (32, 24, 0, 8, 24, 16, 0, 16),
        }
        report = trace["report"]()
        self.assertEqual(set(report), set(expected))
        for name, result in report.items():
            with self.subTest(name=name):
                self.assertEqual(tuple(result.get(k, 0) for k in
                                       ("requests", "first", "later", "incomplete", "busy", "poor", "slow", "drop")),
                                 expected[name])

    def test_missing_steps_and_mismatched_counters(self):
        doc = json.loads((DATA/"rc6/rc6-feedback-4-24-code-f-on.json").read_bytes())
        item = doc["observations"][2]
        item["rows"][0]["accepted"] += 1
        with self.assertRaisesRegex(ValueError, "Mismatched draft totals"):
            trace["tally"](doc)
        item["rows"][0]["accepted"] -= 1
        item["rounds"][0][-1][0] += 1
        with self.assertRaisesRegex(ValueError, "Missing or reordered round"):
            trace["tally"](doc)

    def test_copy_and_budget_limited_rounds_do_not_count(self):
        decide = trace["decision"]
        event = [24576, 6, 6, 2, 380000, 164000, 6, 4, 1]
        copy = [24578, 6, 15, 16, 300000, 164000, 6, 4, 1]
        narrow = [24594, 4, 4, 3, 300000, 164000, 6, 4, 0]
        rounds = [event, copy, narrow] + [event]*5
        self.assertIsNone(decide(rounds[:-1], False))
        self.assertEqual(decide(rounds, False),
                         dict(step=8, busy=True, poor=False, slow=True, drop=False))
        solo = event[:7] + [1, 0]
        drop = event[:6] + [4, 4, 1]
        self.assertTrue(decide([solo] + rounds[1:-1] + [drop], False)["drop"])
        with self.assertRaisesRegex(ValueError, "Unexpected decision"):
            decide(rounds[:-1] + [drop], False)
        with self.assertRaisesRegex(ValueError, "before six"):
            decide([drop] + rounds[1:], False)
        with self.assertRaisesRegex(ValueError, "Bad feedback switch"):
            decide(rounds, True)
        with self.assertRaisesRegex(ValueError, "Depth band changed"):
            decide([event, [32768] + event[1:]], False)

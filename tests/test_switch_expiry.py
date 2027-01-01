"""Check expiry while the first full batch is still serving other clients."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from scripts import warm_switch as ws

DATA = Path(__file__).resolve().parents[1] / "benchmarks/b390-parallel/turns/expiry.json"


def fixture():
    return json.loads(DATA.read_bytes())


class Expiration(unittest.TestCase):
    def test_recent_client_needs_a_recent_peer(self):
        for ages, expected in (([2000000, 2000000], True), ([2000001, 0], False),
                               ([0, 2000001], False), ([0, 2000001, 75, 3000000], True),
                               ([2300000, 10, 0, 2000001], False)):
            b = dict(rows=[dict(slot=0)], since_release_us=ages)
            self.assertIs(ws.wait_expected(b, len(ages)), expected)
        b = dict(rows=[dict(slot=0)])
        self.assertTrue(ws.wait_expected(b, 4))
        for value in (None, [], [True, 1], [-1, 0], [1, 2, 3], [1, 0.25]):
            with self.assertRaisesRegex(ValueError, "Invalid release ages"):
                ws.wait_expected(dict(b, since_release_us=value), 2)

    def test_missed_wait_after_a_long_first_batch(self):
        record = fixture()
        self.assertEqual((record["status"], record["collected"], record["slots"]), ("Missing wait", 39, 4))
        self.assertGreaterEqual(record["min_free_mib"], 256)
        self.assertEqual(len(record["transitions"]), 10)
        for i, row in enumerate(record["transitions"]):
            ages = [row["begin_us"] - v for v in row["end_us"]]
            if i == 0:
                self.assertEqual(ages, [2368990, 936474, 201514, 28853])
            scheduled = ws.wait_expected(dict(rows=[row], since_release_us=ages), 4)
            self.assertEqual(scheduled, bool(row["waits"]))
            self.assertEqual(scheduled, i > 0)

    def test_time_offsets_use_the_preceding_physical_slots(self):
        cases = [dict(mode="all", rows=[dict(slot=1), dict(slot=0)]),
                 dict(mode="leave", rows=[dict(slot=1)])]
        text = (
            "0.57.099.000 id  1 | task 1 | processing task,\n"
            "0.57.100.000 id  0 | task 2 | processing task,\n"
            "0.58.000.002 id  1 | task 1 | stop processing:\n"
            "1.00.200.223 id  0 | task 2 | stop processing:\n"
            "1.00.200.233 id  1 | task 4 | processing task,\n")
        ws.markers(text, cases)
        self.assertEqual(cases[1]["since_release_us"], [10, 2200231])
        self.assertFalse(ws.wait_expected(cases[1], 2))
        for damaged in (text.replace("stop processing:", "released", 1),
                        text.replace("0.58.000.002", "0.60.000.002"),
                        text.replace("1.00.200.233", "missing")):
            with self.assertRaises(ValueError):
                ws.markers(damaged, deepcopy(cases))

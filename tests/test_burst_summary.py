"""Offline checks for concurrent client offsets and prompt reuse."""
import copy
from itertools import count
import unittest
from unittest.mock import patch

from scripts import concurrency as bench


class BurstMetrics(unittest.TestCase):
    def test_partial_text_zero_time_and_submission_order(self):
        values = {"invoice": dict(ok=False, cached=9, prompt=1, first_ms=0),
                  "lock": dict(ok=None, cached=1, prompt=1)}

        def measure(client, base, case, **options):
            return dict(name=case[0], n=4, **values[case[0]])

        times = count()
        with (patch.object(bench, "measure", measure),
              patch.object(bench, "clock", lambda: next(times) / 32)):
            result = bench.burst("unused", "code", 2, reverse=True)
        rows = result["rows"]
        self.assertEqual([r["name"] for r in rows], ["lock", "invoice"])
        self.assertNotIn("first_ms", rows[0])
        self.assertEqual(result["first_seen_ms"], rows[1]["offset_ms"])
        self.assertEqual(result["failed"], ["invoice"])
        self.assertEqual(result["missing_first"], 1)
        self.assertIsNone(result["median_first_ms"])
        self.assertIsNone(result["last_first_ms"])
        self.assertEqual(result["cache_hit_pct"], 83.33)

    def test_earliest_visible_text_is_relative_to_the_same_start(self):
        rows = [dict(name="a", ok=True, first_ms=120.134, n=7, cached=10, prompt=40, offset_ms=1, end_ms=200),
                dict(name="b", ok=None, first_ms=50, n=3, cached=12, prompt=1, offset_ms=80, end_ms=250)]
        copy_before = copy.deepcopy(rows)
        result = bench.summarize_burst("pair", 1, rows)
        self.assertEqual(rows, copy_before)
        self.assertEqual(result["missing_first"], 0)
        self.assertEqual(result["first_seen_ms"], 121.13)
        self.assertEqual(result["median_first_ms"], 125.57)
        self.assertEqual(result["last_first_ms"], 130)
        self.assertEqual(result["cache_hit_pct"], 34.92)
        self.assertEqual(result["wall_s"], 0.25)
        self.assertEqual(result["sum_tps"], 40)

    def test_no_visible_text_and_no_input(self):
        rows = [dict(name="a", ok=False, first_ms=None, n=1, cached=0, prompt=0, offset_ms=1, end_ms=10),
                dict(name="b", ok=None, n=1, cached=0, prompt=0, offset_ms=2, end_ms=20)]
        result = bench.summarize_burst("pair", 0, rows)
        self.assertEqual(result["missing_first"], 2)
        for key in ("first_seen_ms", "median_first_ms", "last_first_ms", "cache_hit_pct"):
            self.assertIsNone(result[key])

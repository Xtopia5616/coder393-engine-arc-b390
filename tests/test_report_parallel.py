"""Acceptance checks for the parallel report's first visible text metrics."""
from contextlib import redirect_stdout
from io import StringIO
import json
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import report_parallel


def run_with(*values):
    batches = []
    for i, requests in enumerate(values):
        rows = [dict(name=str(j), request=str(j), ok=True, first_ms=value, n=2, cached=0)
                for j, value in enumerate(requests)]
        batches.append(dict(repeat=i-1, group="work", wall_s=5, sum_tps=1, rows=rows,
                            failed=[], last_first_ms=500))
    return dict(target="original", complete=True, slots=1, total_ctx=8192, ctx=8192, batches=batches)


class WaitTests(unittest.TestCase):
    def test_visible(self):
        report = report_parallel.compare([run_with([9100] * 10, range(11, 21), range(1, 11))])
        row = report["runs"][0]["groups"]["work"]
        self.assertEqual(row["first_p95_ms"], 19)
        self.assertEqual(row["first_missing"], 0)
        self.assertEqual(row["last_first_ms"], 500)
        text = StringIO()
        with redirect_stdout(text):
            report_parallel.render(report)
        self.assertIn("| p95 first ms | missing first |", text.getvalue().lower())
        self.assertIn("| 19 | 0 |", text.getvalue())

    def test_missing(self):
        run = run_with([-1], [None], [0], [23])
        del run["batches"][-1]["rows"][0]["first_ms"]
        result = report_parallel.compare([run])
        row = result["runs"][0]["groups"]["work"]
        self.assertIsNone(row["first_p95_ms"])
        self.assertEqual(row["first_missing"], 2)
        self.assertEqual(row["speedup"], 1)
        text = StringIO()
        with redirect_stdout(text):
            report_parallel.render(result)
        self.assertIn("| - | 2 |", text.getvalue())

    def test_invalid(self):
        for value in [-1, -0.25, True, False, "2", {}, [], math.nan, math.inf, -math.inf]:
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "first_ms"):
                report_parallel.compare([run_with([0] * 3, [0, None, value])])

    def test_fractional_delays(self):
        for value, shown in [(0, 0), (0.5, 1), (2.5, 3), (2.499, 2), (math.nextafter(0.5, 0), 0),
                             (3.9, 4), (1e-6, 0), (10**30, 10**30)]:
            with self.subTest(value=value):
                report = report_parallel.compare([run_with([100], [value])])
                self.assertEqual(report["runs"][0]["groups"]["work"]["first_p95_ms"], value)
                text = StringIO()
                with redirect_stdout(text):
                    report_parallel.render(report)
                lines = text.getvalue().splitlines()
                self.assertTrue(lines[2].endswith(f"| {shown} | 0 |"))
                self.assertEqual(len({line.count("|") for line in lines[:3]}), 1)

    def test_includes_ungraded_and_failed(self):
        run = run_with([1, 1, 1], [1, 7, 3])
        batch = run["batches"][1]
        batch["rows"][1]["ok"] = None
        batch["rows"][2]["ok"] = False
        batch["failed"] = ["2"]
        report = report_parallel.compare([run])
        self.assertFalse(report["ok"])
        row = report["runs"][0]["groups"]["work"]
        self.assertEqual(row["first_p95_ms"], 7)
        self.assertIsNone(row["speedup"])
        batch["rows"][2]["first_ms"] = 8
        again = report_parallel.compare([run])
        self.assertEqual(again["runs"][0]["groups"]["work"]["first_p95_ms"], 8)

    def test_real_runs(self):
        root = Path(__file__).resolve().parents[1] / "benchmarks" / "b390-parallel" / "rc4"
        data = [json.loads((root / f"slots-{n}.json").read_bytes()) for n in (1, 2, 4)]
        report = report_parallel.compare(data)
        self.assertFalse(report["ok"])
        for run, result in zip(data, report["runs"]):
            for group, row in result["groups"].items():
                xs = [r["first_ms"] for b in run["batches"] if b["group"] == group and b["repeat"] >= 0
                      for r in b["rows"]]
                self.assertEqual(row["first_missing"], xs.count(None))
                expected = None if None in xs else sorted(xs)[math.ceil(.95 * len(xs)) - 1]
                self.assertEqual(row["first_p95_ms"], expected)


if __name__ == "__main__":
    unittest.main()

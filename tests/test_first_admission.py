"""Recheck admission-sensitive choices before the first speculative token."""
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parents[1] / "benchmarks/b390-parallel/turns"
order = runpy.run_path(str(HERE / "compare_order.py"))


class FirstAdmission(unittest.TestCase):
    def test_repeated_mixed_budgets(self):
        rows = order["report"]()
        seen = set()
        for name, expected in (
            ("u4-mixed-0", [[2,0,3,1],[1251,1619,368,368],4,[8,8,8,8],16.286,0,-1]),
            ("u4-mixed-2", [[2,3,1,0],[1251,1619,200007,368],1,[8,8,4,8],15.006,5,-1]),
            ("u4-mixed-3", [[3,0,2,1],[1251,1619,368,200007],2,[8,8,0,0],15.155,5,-1]),
            ("u4-repeat-0", [[3,1,2,0],[1251,1619,200007,368],4,[8,8,8,8],15.867,0,26]),
            ("u4-repeat-2", [[2,1,0,3],[1251,1619,200007,368],4,[8,8,6,8],14.528,6,30]),
            ("u4-repeat-3", [[1,2,3,0],[1251,1619,200007,368],2,[8,8,4,8],15.009,4,18]),
            ("u4-array-0", [[0,1,2,3],[1251,1619,200007,368],4,[8,8,8,8],15.953,0,-1]),
            ("u4-array-2", [[0,1,2,3],[1251,1619,200007,368],4,[8,8,3,8],14.054,7,-1]),
            ("u4-array-3", [[0,1,2,3],[1251,1619,200007,368],4,[8,8,4,8],14.465,5,-1]),
            ("u4-pinned-0", [[0,1,2,3],[1251,1619,200007,368],4,[8,8,8,8],16.52,0,-1]),
            ("u4-pinned-2", [[0,1,2,3],[1251,1619,200007,368],4,[8,8,8,8],14.698,7,-1]),
            ("u4-pinned-3", [[0,1,2,3],[1251,1619,200007,368],4,[8,8,8,8],14.684,7,-1]),
        ):
            with self.subTest(name=name):
                r = rows[name]
                actual = [r["order"], r["first"], r["same_top"], r["same_normal"],
                          r["normal_s"], r["faster"], r.get("same_rerun", -1)]
                self.assertEqual(actual, expected)
                seen.add(name)
        self.assertEqual(seen, set(rows))

    def test_reject_mislabeled_start(self):
        _, d = order["load"]("array", 3)
        _, base = order["load"]("array", 0)
        d["ordered"] = False
        with self.assertRaisesRegex(ValueError, "Initial mode"):
            order["score"]("array", 3, d, base)

    def test_reject_switched_libraries(self):
        _, d = order["load"]("repeat", 2)
        _, base = order["load"]("repeat", 0)
        d["files"]["llama-server-impl.dll"] = "0"*64
        with self.assertRaisesRegex(ValueError, "Wrong control"):
            order["score"]("repeat", 2, d, base)

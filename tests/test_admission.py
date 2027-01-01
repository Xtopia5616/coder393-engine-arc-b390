"""Exercise both boundaries of a UTF-8 character and a partially filled queue."""
import copy
import json
from pathlib import Path
import unittest

from scripts import admission, byte_scores

ROOT = Path(__file__).resolve().parents[1] / "benchmarks" / "b390-parallel"
DATA = ROOT / "turns"


def read(name, source=DATA):
    return json.loads((source / (name+".json")).read_bytes())


class TokenBoundaries(unittest.TestCase):
    def test_only_native_byte_pieces_lacked_scores(self):
        for name, n in (("ref-bytes2", 2), ("queue-bytes2", 2), ("queue-bytes4", 4)):
            data = read(name)
            with self.subTest(name=name):
                self.assertEqual(data["slots"], n)
                self.assertGreaterEqual(data["min_free_mib"], 256)
                self.assertEqual(data["scores"], byte_scores.evaluate(data))
                expected = 0 if name.startswith("ref-") else n
                self.assertEqual(data["scores"], dict(ascii=n, partial=expected, complete=expected))

    def test_probe_requires_complete_coverage(self):
        d = read("queue-bytes2")
        for key in ("partial", "ascii", "complete"):
            bad = copy.deepcopy(d)
            bad["rows"][key].pop()
            with self.assertRaises(ValueError):
                byte_scores.evaluate(bad)
            for field in ("pieces", "ids", "counts"):
                bad = copy.deepcopy(d)
                bad["rows"][key][0][field].pop(0)
                self.assertEqual(byte_scores.evaluate(bad)[key], 1)

    def test_byte_count_and_token_id_must_both_match(self):
        d = read("queue-bytes2")
        row = d["rows"]["partial"][1]
        row["pieces"][0][0] ^= 1
        full = d["rows"]["complete"][0]
        full["ids"][0] = d["plain"]
        self.assertEqual(byte_scores.evaluate(d), dict(ascii=2, partial=1, complete=1))


class QueuedRequests(unittest.TestCase):
    def test_change_only_the_requested_history(self):
        from unittest.mock import patch
        def make(base, n, slot):
            return list(range(1000*slot, 1000*slot+n+11*slot))
        with patch.object(admission.resident, "history", make):
            for n in (2, 4):
                before = admission.histories(None, n)
                for changed in range(n):
                    after = admission.histories(None, n, changed)
                    for i, (a, b) in enumerate(zip(before, after, strict=True)):
                        self.assertEqual((a[:96], a[352:]), (b[:96], b[352:]))
                        self.assertEqual(b[96:352], a[96:352][::-1] if i == changed else a[96:352])
                for bad in (True, -1, n):
                    with self.assertRaisesRegex(ValueError, "source history"):
                        admission.histories(None, n, bad)

    def test_no_idle_saves_is_a_distinct_control(self):
        d = dict(read("queue-admit4"), keep_idle=True)
        with self.assertRaisesRegex(ValueError, "Idle history was saved"):
            admission.verify(d)
        d["cache"] = dict(saves=0, restores=0, retained=0)
        self.assertEqual(admission.verify(d), d["cache"])
        for k in d["cache"]:
            with self.assertRaises(ValueError):
                admission.verify(dict(d, cache={**d["cache"], k: 1}))
        with self.assertRaisesRegex(ValueError, "source history"):
            admission.verify(dict(d, change_slot=4))

    def test_mixed_queue_drains(self):
        for n in (2, 4):
            for off in ("", "-off"):
                d = read(f"queue-admit{n}{off}")
                with self.subTest(slots=n, off=off):
                    self.assertEqual(d["no_queue_reuse"], bool(off))
                    self.assertEqual(admission.verify(d), d["cache"])
                    for index, key in ((2, "input"), (5, "cached"), (6, "cached"), (7, "prompt")):
                        changed = copy.deepcopy(d)
                        row = changed["cases"][index]["rows"][0]
                        if key == "input":
                            row[key] = changed["cases"][index-1]["rows"][0][key]
                        else:
                            row[key] += 1
                        with self.assertRaises(ValueError):
                            admission.verify(changed)
                    d["cache"]["retained"] = 1 if off else 0
                    with self.assertRaises(ValueError):
                        admission.verify(d)

    def test_disabled_queue_is_a_matched_control(self):
        for n in (2, 4):
            off = read(f"queue-admit{n}-off")
            on = read(f"queue-admit{n}")
            self.assertEqual(off["files"], on["files"])
            for step, other in zip(on["cases"], off["cases"], strict=True):
                self.assertEqual([r["input"] for r in step["rows"]], [r["input"] for r in other["rows"]])
            self.assertLess(on["cache"]["saves"], off["cache"]["saves"])
            self.assertLess(on["cache"]["restores"], off["cache"]["restores"])
            pairs = [(a, b) for new, ref in zip(on["cases"], off["cases"], strict=True)
                     for a, b in zip(new["rows"], ref["rows"], strict=True)]
            observed = [sum(a[k] == b[k] for a, b in pairs) for k in ("slot", "cached", "output", "top")]
            self.assertEqual(observed, {2: [14, 14, 14, 14], 4: [25, 28, 27, 7]}[n])
            if n == 4:
                pos = admission.STEPS.index("replay")
                for d, best in ((off, 32), (on, 29)):
                    self.assertEqual(d["cases"][pos]["rows"][2]["top"][0][0], best)

    def test_reject_reuse_beyond_an_edit(self):
        d = read("queue-admit4")
        r = d["cases"][4]["rows"][-1]
        r["cached"] += r["prompt"] - 3
        r["prompt"] = 3
        with self.assertRaises(ValueError):
            admission.verify(d)
